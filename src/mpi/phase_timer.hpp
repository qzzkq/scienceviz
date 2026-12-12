#pragma once

#include <mpi.h>
#include <array>

namespace svmpi {

// Single-threaded MPI driver. Nested regions charge elapsed time to the
// innermost active phase, including time spent waiting in its MPI calls.
enum class Phase { driver, hydro, poisson, exchange, output, count };
struct PhaseTimes {
    std::array<double, static_cast<unsigned>(Phase::count)> seconds{};
    Phase current = Phase::driver;
    double since = 0;
    void enter(Phase next) {
        const double now = MPI_Wtime();
        seconds[static_cast<unsigned>(current)] += now - since;
        current = next;
        since = now;
    }
};
inline thread_local PhaseTimes* active_times = nullptr;

class PhaseScope {
public:
    explicit PhaseScope(Phase phase) {
        if (active_times) {
            previous_ = active_times->current;
            active_times->enter(phase);
        }
    }
    ~PhaseScope() { if (active_times) active_times->enter(previous_); }
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;
private:
    Phase previous_ = Phase::driver;
};
}
