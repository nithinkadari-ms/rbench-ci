// Index comparison driver.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/blevesearch/bleve/v2"
	"github.com/blevesearch/bleve/v2/analysis/analyzer/custom"
	"github.com/blevesearch/bleve/v2/analysis/analyzer/keyword"
	"github.com/blevesearch/bleve/v2/analysis/tokenizer/whitespace"
	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/mapping"
	"github.com/blevesearch/bleve/v2/search"
	"github.com/blevesearch/bleve/v2/search/query"
	indexapi "github.com/blevesearch/bleve_index_api"
)

type passage struct {
	ID int `json:"id"`
	File int `json:"file"`
	Base int `json:"base"`
	Text string `json:"text"`
}

type request struct {
	Seq int `json:"seq"`
	Op string `json:"op"`
	Text string `json:"text"`
	Bases []int `json:"bases"`
	Files []int `json:"files"`
	Path string `json:"path"`
	Gated bool `json:"gated"`
	Scores bool `json:"scores"`
	Global bool `json:"global"`
}

func lexicalMapping() *mapping.IndexMappingImpl {
	m := bleve.NewIndexMapping()
	m.ScoringModel = indexapi.BM25Scoring
	m.DefaultMapping = bleve.NewDocumentStaticMapping()
	// Register a whitespace analyzer with no language-specific token filters.
	if err := m.AddCustomAnalyzer("kit_space", map[string]interface{}{
		"type": custom.Name, "tokenizer": whitespace.Name,
	}); err != nil { panic(err) }
	for _, name := range []string{"text", "base", "file"} {
		f := bleve.NewTextFieldMapping()
		f.Store, f.IncludeInAll, f.IncludeTermVectors, f.DocValues = false, false, false, false
		f.Analyzer = keyword.Name
		if name == "text" { f.Analyzer = "kit_space" }
		m.DefaultMapping.AddFieldMappingsAt(name, f)
	}
	return m
}

func readPassages(path string, visit func(passage) error) error {
	f, err := os.Open(path)
	if err != nil { return err }
	defer f.Close()
	s := bufio.NewScanner(f)
	s.Buffer(make([]byte, 65536), 1024*1024)
	for s.Scan() {
		var p passage
		if err := json.Unmarshal(s.Bytes(), &p); err != nil { return err }
		if err := visit(p); err != nil { return err }
	}
	return s.Err()
}

func addPassage(batch *bleve.Batch, p passage) error {
	return batch.Index(strconv.Itoa(p.ID), map[string]string{
		"text": p.Text, "base": strconv.Itoa(p.Base), "file": strconv.Itoa(p.File),
	})
}

func forceMerge(idx bleve.Index) error {
	advanced, err := idx.Advanced()
	if err != nil { return err }
	return advanced.(*scorch.Scorch).ForceMerge(context.Background(), nil)
}

func build(path, corpus string) error {
	idx, err := bleve.New(path, lexicalMapping())
	if err != nil { return err }
	batch := idx.NewBatch()
	err = readPassages(corpus, func(p passage) error {
		if err := addPassage(batch, p); err != nil { return err }
		if batch.Size() >= 2000 {
			if err := idx.Batch(batch); err != nil { return err }
			batch = idx.NewBatch()
		}
		return nil
	})
	if err == nil && batch.Size() > 0 { err = idx.Batch(batch) }
	if err == nil { err = forceMerge(idx) }
	closeErr := idx.Close()
	if err != nil { return err }
	return closeErr
}

func term(field, text string) *query.TermQuery {
	t := bleve.NewTermQuery(text)
	t.SetField(field)
	return t
}

func searchIndex(idx bleve.Index, r request) (map[string]interface{}, error) {
	start := time.Now()
	var words []query.Query
	for _, word := range strings.Fields(r.Text) { words = append(words, term("text", word)) }
	var q query.Query = bleve.NewDisjunctionQuery(words...)
	var filters []query.Query
	for _, b := range r.Bases { filters = append(filters, term("base", strconv.Itoa(b))) }
	for _, f := range r.Files { filters = append(filters, term("file", strconv.Itoa(f))) }
	if len(filters) > 0 {
		b := bleve.NewBooleanQuery()
		if len(words) == 0 { q = bleve.NewMatchAllQuery() }
		b.AddMust(q)
		b.AddFilter(bleve.NewDisjunctionQuery(filters...))
		q = b
	}
	req := bleve.NewSearchRequestOptions(q, 150, 0, false)
	ctx := context.Background()
	if r.Global { ctx = context.WithValue(ctx, search.SearchTypeKey, search.GlobalScoring) }
	result, err := idx.SearchInContext(ctx, req)
	if err != nil { return nil, err }
	if result.Status != nil && result.Status.Failed != 0 {
		return nil, fmt.Errorf("index search failed: %v", result.Status.Errors)
	}
	ids := make([]int, 0, len(result.Hits))
	scores := make([]float64, 0, len(result.Hits))
	for _, h := range result.Hits {
		id, err := strconv.Atoi(h.ID)
		if err != nil { return nil, err }
		ids = append(ids, id)
		if r.Scores { scores = append(scores, h.Score) }
	}
	out := map[string]interface{}{"ids": ids, "ms": float64(time.Since(start)) / float64(time.Millisecond)}
	if r.Scores { out["scores"] = scores }
	return out, nil
}

func serve(paths []string) error {
	var output sync.Mutex
	write := func(out map[string]interface{}) {
		output.Lock()
		defer output.Unlock()
		if err := json.NewEncoder(os.Stdout).Encode(out); err != nil { panic(err) }
	}
	// Only the crash probe arms this event. It blocks inside Batch before introduction.
	var armed int
	scorch.RegistryEventCallbacks["kit_crash"] = func(event scorch.Event) bool {
		if event.Kind == scorch.EventKindBatchIntroductionStart && armed != 0 {
			write(map[string]interface{}{"seq": armed, "stage": "before_introduction"})
			select {}
		}
		return true
	}
	var indexes []bleve.Index
	for _, path := range paths {
		idx, err := bleve.OpenUsing(path, map[string]interface{}{"eventCallbackName": "kit_crash"})
		if err != nil { return err }
		idx.SetName(path)
		indexes = append(indexes, idx)
		defer idx.Close()
	}
	idx := indexes[0]
	var reader bleve.Index = idx
	if len(indexes) > 1 {
		alias := bleve.NewIndexAlias(indexes...)
		if err := alias.SetIndexMapping(idx.Mapping()); err != nil { return err }
		reader = alias
	}
	var writers sync.Mutex
	var pending sync.WaitGroup
	write(map[string]interface{}{"ready": true})
	s := bufio.NewScanner(os.Stdin)
	for s.Scan() {
		var r request
		if err := json.Unmarshal(s.Bytes(), &r); err != nil { return err }
		pending.Add(1)
		go func() {
			defer pending.Done()
			out := map[string]interface{}{}
			var err error
			switch r.Op {
			case "query":
				out, err = searchIndex(reader, r)
			case "count":
				out["count"], err = reader.DocCount()
				if err == nil && len(indexes) == 1 {
					var advanced indexapi.Index
					advanced, err = idx.Advanced()
					if err == nil {
						out["segments"] = advanced.(*scorch.Scorch).StatsMap()["num_root_filesegments"]
					}
				}
			case "delete", "add":
				writers.Lock()
				defer writers.Unlock()
				batch := idx.NewBatch()
				if r.Op == "add" {
					err = readPassages(r.Path, func(p passage) error { return addPassage(batch, p) })
				} else {
					for _, f := range r.Files {
						for p := 0; p < 40; p++ { batch.Delete(strconv.Itoa(f*40+p)) }
					}
				}
				if err == nil {
					if r.Gated { armed = r.Seq }
					err = idx.Batch(batch)
				}
			default:
				err = fmt.Errorf("unknown operation %s", r.Op)
			}
			if err != nil { out = map[string]interface{}{"error": err.Error()} }
			out["seq"] = r.Seq
			write(out)
		}()
	}
	pending.Wait()
	return s.Err()
}

func run(args []string) error {
	switch args[0] {
	case "build": return build(args[1], args[2])
	case "serve": return serve(args[1:])
	case "compact":
		idx, err := bleve.Open(args[1])
		if err != nil { return err }
		err = forceMerge(idx)
		closeErr := idx.Close()
		if err != nil { return err }
		return closeErr
	}
	return fmt.Errorf("unknown mode %s", args[0])
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
