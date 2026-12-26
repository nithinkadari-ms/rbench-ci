// Index comparison vector driver.
//go:build vectors

package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"time"

	"github.com/blevesearch/bleve/v2"
	"github.com/blevesearch/bleve/v2/index/scorch"
	"github.com/blevesearch/bleve/v2/mapping"
	indexapi "github.com/blevesearch/bleve_index_api"
)

const dims = 1024
const top = 150

func eachVector(path string, visit func(int, []float32) error) error {
	f, err := os.Open(path)
	if err != nil { return err }
	defer f.Close()
	r := bufio.NewReaderSize(f, 1024*1024)
	for i := 0; ; i++ {
		v := make([]float32, dims)
		err := binary.Read(r, binary.LittleEndian, v)
		if errors.Is(err, io.EOF) { return nil }
		if err != nil { return err }
		if err := visit(i, v); err != nil { return err }
	}
}

func vectorBuild(path, source string) error {
	m := bleve.NewIndexMapping()
	m.DefaultMapping = bleve.NewDocumentStaticMapping()
	v := mapping.NewVectorFieldMapping()
	v.Dims = dims
	v.Similarity = indexapi.EuclideanDistance
	v.VectorIndexOptimizedFor = "recall"
	m.DefaultMapping.AddFieldMappingsAt("vector", v)
	idx, err := bleve.New(path, m)
	if err != nil { return err }
	batch := idx.NewBatch()
	addErr := eachVector(source, func(i int, vector []float32) error {
		if err := batch.Index(strconv.Itoa(i), map[string]interface{}{"vector": vector}); err != nil { return err }
		if batch.Size() == 5000 {
			if err := idx.Batch(batch); err != nil { return err }
			batch = idx.NewBatch()
		}
		return nil
	})
	if addErr == nil && batch.Size() > 0 { addErr = idx.Batch(batch) }
	if addErr == nil {
		var advanced indexapi.Index
		advanced, addErr = idx.Advanced()
		if addErr == nil { addErr = advanced.(*scorch.Scorch).ForceMerge(context.Background(), nil) }
	}
	closeErr := idx.Close()
	if addErr != nil { return addErr }
	return closeErr
}

type answer struct {
	IDs []int `json:"ids"`
	Ms float64 `json:"ms"`
}

func vectorQuery(path, source, destination string, nprobe int) error {
	idx, err := bleve.Open(path)
	if err != nil { return err }
	defer idx.Close()
	centroids, err := idx.(bleve.InsightsIndex).CentroidCardinalities("vector", 10, true)
	if err != nil { return err }
	if len(centroids) == 0 { return errors.New("no IVF centroids found in the vector index") }
	count, err := idx.DocCount()
	if err != nil { return err }
	var answers []answer
	err = eachVector(source, func(i int, vector []float32) error {
		start := time.Now()
		q := bleve.NewSearchRequestOptions(bleve.NewMatchNoneQuery(), top, 0, false)
		q.AddKNN("vector", vector, top, 1.0)
		if nprobe > 0 {
			q.KNN[0].Params = json.RawMessage(fmt.Sprintf(`{"ivf_nprobe_pct":%d}`, nprobe))
		}
		got, err := idx.Search(q)
		if err != nil { return err }
		ids := make([]int, 0, len(got.Hits))
		for _, h := range got.Hits {
			id, err := strconv.Atoi(h.ID)
			if err != nil { return err }
			ids = append(ids, id)
		}
		answers = append(answers, answer{ids, float64(time.Since(start)) / float64(time.Millisecond)})
		return nil
	})
	if err != nil { return err }
	result, err := os.Create(destination)
	if err != nil { return err }
	writeErr := json.NewEncoder(result).Encode(map[string]interface{}{
		"ivf_centroids_returned": len(centroids), "count": count, "answers": answers,
	})
	closeErr := result.Close()
	if writeErr != nil { return writeErr }
	return closeErr
}

func vectorMain() error {
	if os.Args[1] == "build" { return vectorBuild(os.Args[2], os.Args[3]) }
	nprobe, err := strconv.Atoi(os.Args[5])
	if err != nil { return err }
	return vectorQuery(os.Args[2], os.Args[3], os.Args[4], nprobe)
}

func main() {
	if err := vectorMain(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
