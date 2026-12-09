#pragma once

#include <cstddef>
#include <tuple>
#include <utility>
#include <vector>

#include "Kosmic/Stage/Recorder.h"
#include "Kosmic/Strategy/Strategy.h"

namespace kosmic::stdlib::stage {

/// Core-integrated periodic recorder that invokes any `kosmic::core::strategy::Mapping`
/// every `stride` steps (and on `recordFinal`) and forwards the mapped result to `SinkFn`
/// (or buffers it in memory when `SinkFn` is omitted).
/// Satisfies `kosmic::core::stage::Recorder<Self, Config, Context>`.
template <typename MappingStrategy, typename SinkFn>
class PeriodicMappingRecorder {
 public:
  PeriodicMappingRecorder(std::size_t stride, MappingStrategy mapping, SinkFn sink)
      : stride_(stride > 0 ? stride : 1),
        mapping_(std::move(mapping)),
        sink_(std::move(sink)) {}

  template <typename Context, typename Config>
  void record(const Context& ctx, const Config& config) {
    if (config.clock.step_count % stride_ == 0) {
      sink_(mapping_.apply(ctx, config));
      ++record_count_;
    }
  }

  template <typename Context, typename Config>
  void recordFinal(const Context& ctx, const Config& config) {
    sink_(mapping_.apply(ctx, config));
    ++record_count_;
  }

  [[nodiscard]] std::size_t recordCount() const noexcept { return record_count_; }

 private:
  std::size_t stride_ = 1;
  MappingStrategy mapping_;
  SinkFn sink_;
  std::size_t record_count_ = 0;
};

/// Composes multiple `stage::Recorder`s into a single recorder.
/// Satisfies `kosmic::core::stage::Recorder<Self, Config, Context>`.
template <typename... Recorders>
class MultiRecorder {
 public:
  explicit MultiRecorder(Recorders... recs) : recorders_(std::move(recs)...) {}

  template <typename Context, typename Config>
  void record(const Context& ctx, const Config& config) {
    std::apply([&](auto&... r) { (r.record(ctx, config), ...); }, recorders_);
  }

  template <typename Context, typename Config>
  void recordFinal(const Context& ctx, const Config& config) {
    std::apply([&](auto&... r) { (r.recordFinal(ctx, config), ...); }, recorders_);
  }

 private:
  std::tuple<Recorders...> recorders_;
};

}  // namespace kosmic::stdlib::stage
