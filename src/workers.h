#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

namespace fd {
// One synchronous job per stream. The caller owns lane zero. The job, its
// input and any stack captures stay alive until every lane has returned.
class Workers {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable ready, done;
    bool stop = false;
    unsigned generation = 0;
    int pending = 0;
    void* context = nullptr;
    void (*function)(void*, int) = nullptr;

    void loop(int lane) {
        unsigned seen = 0;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stop || seen != generation; });
            if (stop)
                return;
            seen = generation;
            lock.unlock();
            function(context, lane);
            lock.lock();
            if (--pending == 0)
                done.notify_one();
        }
    }

  public:
    // Start after construction so a partially started pool is joined on failure.
    void start(int extra) {
        threads.reserve(extra);
        for (int i = 1; i <= extra; ++i)
            threads.emplace_back([this, i] { loop(i); });
    }
    ~Workers() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        ready.notify_all();
        for (auto& t : threads)
            t.join();
    }
    bool pair() const { return threads.size() == 1; }
    size_t bytes() const { return sizeof(*this) + threads.capacity() * sizeof(std::thread); }

    template <class Job> void run(Job job) {
        std::unique_lock<std::mutex> lock(mutex);
        context = &job;
        function = [](void* opaque, int lane) { (*static_cast<Job*>(opaque))(lane); };
        pending = int(threads.size());
        ++generation;
        lock.unlock();
        ready.notify_all();
        job(0);
        lock.lock();
        done.wait(lock, [&] { return pending == 0; });
        context = nullptr;
        function = nullptr;
    }
};

// Each side publishes a disjoint band before its neighbour reads the seam.
// The second arrival completes this phase and cannot complete the next alone.
class PairBarrier {
    std::atomic<unsigned> arrivals{0};
    std::mutex mutex;
    std::condition_variable ready;
    std::atomic<int> sleepers{0};

  public:
    void wait() {
        const auto ticket = arrivals.fetch_add(1);
        if (ticket & 1) {
            if (sleepers.load() != 0) {
                std::lock_guard<std::mutex> lock(mutex);
                ready.notify_all();
            }
            return;
        }
        // Most bands complete within a short spin. If the other thread is
        // descheduled, park until it arrives instead of burning the core.
        for (int i = 0; i < 8192; ++i)
            if (arrivals.load(std::memory_order_acquire) != ticket + 1)
                return;
        std::unique_lock<std::mutex> lock(mutex);
        // Use a common sequential order for registering a sleeper and the
        // second arrival. Either it observes us, or the predicate is true.
        ++sleepers;
        ready.wait(lock, [&] { return arrivals.load() != ticket + 1; });
        --sleepers;
    }
};
} // namespace fd
