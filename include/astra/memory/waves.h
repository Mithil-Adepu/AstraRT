#pragma once
#include "planner.h"
namespace astra {
// Requires a validated graph and checked sequential plan. Each inner vector
// is an unordered set of nodes. A barrier separates consecutive waves.
using Waves = std::vector<std::vector<int>>;
Waves plan_waves(const Graph &, const Plan &);
} // namespace astra
