// Exact max--min compositions in Eq. (33). Sort each membership and relation row once.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <thread>
#include <vector>

namespace {
double compose(const double* relation, const std::vector<double>& membership,
               const std::vector<int>& order, const int* relation_order,
               bool reverse, double bound) {
    // Either sorted traversal bounds all remaining candidates in its own order.
    const int n = static_cast<int>(order.size());
    for (int step = 0; step < n; ++step) {
        const int col = order[reverse ? n - 1 - step : step];
        const double value = reverse ? 1 - membership[col] : membership[col];
        const int related = relation_order[step];
        if (value <= bound || relation[related] <= bound) {
            break;
        }
        bound = std::max(bound, std::min(relation[col], value));
        const double related_membership = reverse ? 1 - membership[related] : membership[related];
        bound = std::max(bound, std::min(relation[related], related_membership));
    }
    return bound;
}
}

extern "C" __declspec(dllexport)
void mkmad_accumulate(const double* own, const double* other, int n,
                      int threads, double* score) {
    std::vector<int> relation_order(static_cast<size_t>(n) * n);
    for (int y = 0; y < n; ++y) {
        const size_t offset = static_cast<size_t>(y) * n;
        int* begin = relation_order.data() + offset;
        const double* relation = other + offset;
        std::iota(begin, begin + n, 0);
        std::sort(begin, begin + n, [=](int a, int b) {
            return relation[a] > relation[b];
        });
    }
    std::atomic<int> next{0};
    auto worker = [&]() {
        std::vector<double> membership(n);
        std::vector<int> order(n);
        for (int row = next++; row < n; row = next++) {
            std::copy_n(own + static_cast<size_t>(row) * n, n, membership.data());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return membership[a] > membership[b];
            });
            double lower_sum = 0;
            double upper_sum = 0;
            for (int y = 0; y < n; ++y) {
                const size_t offset = static_cast<size_t>(y) * n;
                const double* relation = other + offset;
                const int* sorted_relation = relation_order.data() + offset;
                upper_sum += compose(relation, membership, order, sorted_relation, false, membership[y]);
                lower_sum += 1 - compose(relation, membership, order, sorted_relation, true, 1 - membership[y]);
            }
            const double mass = std::accumulate(membership.begin(), membership.end(), 0.0) / n;
            score[row] += (1 - lower_sum / upper_sum * mass) * (1 - std::cbrt(mass)) / n;
        }
    };
    std::vector<std::thread> peers;
    for (int i = 1; i < threads; ++i) {
        peers.emplace_back(worker);
    }
    worker();
    for (std::thread& peer : peers) {
        peer.join();
    }
}
