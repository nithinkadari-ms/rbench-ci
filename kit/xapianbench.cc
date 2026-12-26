// Index comparison driver.
#include <xapian.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

static Xapian::Database open_readers(const std::vector<std::string>& paths) {
    Xapian::Database db;
    for (const auto& path : paths) db.add_database(Xapian::Database(path));
    return db;
}

static void add_passages(Xapian::WritableDatabase& db, const std::string& file,
                         bool bulk) {
    std::ifstream input(file);
    if (!input) throw std::runtime_error("cannot open " + file);
    std::string line;
    size_t count = 0;
    while (std::getline(input, line)) {
        auto row = json::parse(line);
        Xapian::Document doc;
        doc.set_data(row.at("id").dump());
        doc.add_boolean_term("B" + row.at("base").dump());
        doc.add_boolean_term("F" + row.at("file").dump());
        std::istringstream text(row.at("text").get<std::string>());
        for (std::string word; text >> word;) doc.add_term("T" + word);
        db.add_document(doc);
        if (bulk && ++count % 2000 == 0) db.commit();
    }
    if (!input.eof()) throw std::runtime_error("error reading " + file);
}

static Xapian::Query disjunction(const std::vector<Xapian::Query>& terms) {
    return Xapian::Query(Xapian::Query::OP_OR, terms.begin(), terms.end());
}

static json search(Xapian::Database& db, const json& request, Clock::time_point start) {
    std::istringstream text(request.value("text", ""));
    std::vector<Xapian::Query> terms;
    for (std::string word; text >> word;) terms.emplace_back("T" + word);
    Xapian::Query q = terms.empty() ? Xapian::Query::MatchAll : disjunction(terms);
    std::vector<Xapian::Query> filters;
    for (int base : request.value("bases", std::vector<int>{}))
        filters.emplace_back("B" + std::to_string(base));
    for (int file : request.value("files", std::vector<int>{}))
        filters.emplace_back("F" + std::to_string(file));
    if (!filters.empty()) q = Xapian::Query(Xapian::Query::OP_FILTER, q, disjunction(filters));

    Xapian::Enquire enquire(db);
    enquire.set_weighting_scheme(Xapian::BM25Weight(1.2, 0.0, 0.0, 0.75, 0.0));
    enquire.set_query(q);
    const auto mset = enquire.get_mset(0, 150);
    std::vector<int> ids;
    std::vector<double> scores;
    const bool return_scores = request.value("scores", false);
    for (auto hit = mset.begin(); hit != mset.end(); ++hit) {
        ids.push_back(std::stoi(hit.get_document().get_data()));
        if (return_scores) scores.push_back(hit.get_weight());
    }
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    json result = {{"ids", ids}, {"ms", ms}};
    if (return_scores) result["scores"] = scores;
    return result;
}

static int serve(const std::vector<std::string>& paths) {
    auto initial = open_readers(paths);
    std::mutex output_mutex;
    const auto send = [&](const json& out) {
        std::lock_guard guard(output_mutex);
        std::cout << out.dump() << std::endl;
    };
    const auto reply = [&](int seq, auto operation) {
        json result;
        try {
            result = operation();
        } catch (const Xapian::Error& err) {
            result = {{"error", err.get_description()}};
        } catch (const std::exception& err) {
            result = {{"error", err.what()}};
        }
        result["seq"] = seq;
        send(result);
    };

    std::atomic<unsigned> revision{0};
    std::atomic<unsigned> retries{0};
    std::mutex queue_mutex;
    std::condition_variable queue_ready;
    std::deque<json> queue;
    bool input_ended = false;
    std::vector<std::thread> readers;
    for (int i = 0; i < 25; ++i) {
        readers.emplace_back([&] {
            Xapian::Database db;
            bool opened = false;
            unsigned seen = 0;
            for (;;) {
                json request;
                {
                    std::unique_lock lock(queue_mutex);
                    queue_ready.wait(lock, [&] { return input_ended || !queue.empty(); });
                    if (queue.empty()) return;
                    request = std::move(queue.front());
                    queue.pop_front();
                }
                reply(request.at("seq").get<int>(), [&]() -> json {
                    const auto start = Clock::now();
                    const auto current = revision.load();
                    if (!opened) {
                        db = open_readers(paths);
                        opened = true;
                        seen = current;
                    } else if (seen != current) {
                        db.reopen();
                        seen = current;
                    }
                    for (int attempt = 0;; ++attempt) {
                        try {
                            if (request.at("op") == "count")
                                return {{"count", db.get_doccount()}, {"retries", retries.load()}};
                            return search(db, request, start);
                        } catch (const Xapian::DatabaseModifiedError&) {
                            if (attempt == 2) throw;
                            ++retries;
                            db.reopen();
                        }
                    }
                });
            }
        });
    }

    std::thread writer;
    send({{"ready", true}});
    initial.close();
    for (std::string line; std::getline(std::cin, line);) {
        auto request = json::parse(line);
        const auto op = request.at("op").get<std::string>();
        if (op == "query" || op == "count") {
            {
                std::lock_guard guard(queue_mutex);
                queue.push_back(std::move(request));
            }
            queue_ready.notify_one();
            continue;
        }
        if (writer.joinable()) writer.join();
        writer = std::thread([&, request = std::move(request), op] {
            const int seq = request.at("seq").get<int>();
            reply(seq, [&]() -> json {
                Xapian::WritableDatabase db(paths.at(0), Xapian::DB_OPEN);
                db.begin_transaction(true);
                if (op == "add") {
                    add_passages(db, request.at("path").get<std::string>(), false);
                } else if (op == "delete") {
                    for (int file : request.at("files")) db.delete_document("F" + std::to_string(file));
                } else {
                    throw std::runtime_error("unknown operation: " + op);
                }
                if (request.value("gated", false)) {
                    send({{"seq", seq}, {"stage", "before_commit"}});
                    for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
                }
                db.commit_transaction();
                ++revision;
                return json::object();
            });
        });
    }
    {
        std::lock_guard guard(queue_mutex);
        input_ended = true;
    }
    queue_ready.notify_all();
    for (auto& thread : readers) thread.join();
    if (writer.joinable()) writer.join();
    return 0;
}

int main(int argc, char** argv) {
    try {
        const std::string mode = argv[1];
        if (mode == "serve") return serve(std::vector<std::string>(argv + 2, argv + argc));
        if (mode == "build") {
            Xapian::WritableDatabase db(argv[2], Xapian::DB_CREATE | Xapian::DB_BACKEND_GLASS);
            add_passages(db, argv[3], true);
            db.commit();
        } else if (mode == "compact") {
            Xapian::Database db(argv[2]);
            db.compact(argv[3]);
        } else if (mode == "try-writer") {
            try {
                Xapian::WritableDatabase db(argv[2], Xapian::DB_OPEN);
                return 0;
            } catch (const Xapian::DatabaseLockError& err) {
                std::cerr << err.get_description() << '\n';
                return 73;
            }
        } else {
            throw std::runtime_error("unknown mode: " + mode);
        }
    } catch (const Xapian::Error& err) {
        std::cerr << err.get_description() << '\n';
        return 1;
    } catch (const std::exception& err) {
        std::cerr << err.what() << '\n';
        return 1;
    }
    return 0;
}
