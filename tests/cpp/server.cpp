#include "astra/gpt/server.h"
#include "gpt_fixture.h"
#include <gtest/gtest.h>
#include <random>
#include <thread>
using namespace astra;
using namespace astra::gpt;
TEST(Server, ConcurrentGreedyAndDrain) {
  Config cfg{5, 4, 2, 1, 8};
  auto w = fixture_weights();
  std::mt19937 rng(42);
  for (auto &[name, p] : w)
    for (auto &x : p.values)
      x = std::uniform_real_distribution<float>(-1, 1)(rng);
  std::vector<Ticket> tickets(1024);
  {
    Server server(PagedDecoder::create(cfg, w, {2, 5}, 2, 7).take(), 4,
                  tickets.size());
    EXPECT_FALSE(server.submit({}, 1).ok());
    EXPECT_FALSE(server.submit({9}, 1).ok());
    EXPECT_FALSE(server.submit({0}, 6).ok());
    std::vector<std::thread> clients;
    for (size_t j = 0; j < 8; ++j)
      clients.emplace_back([&, j] {
        for (size_t i = j; i < tickets.size(); i += 8) {
          auto t = server.submit({int(i % 8), int(i % 7)}, 1 + i % 4);
          ASSERT_TRUE(t.ok());
          tickets[i] = t.take();
        }
      });
    for (auto &client : clients)
      client.join();
  }
  auto serial = Decoder::create(cfg, w, {2, 5}).take();
  float scores[8];
  for (size_t i = 0; i < tickets.size(); ++i) {
    int prompt[] = {int(i % 8), int(i % 7)};
    ASSERT_TRUE(serial.prefill(prompt, scores).ok());
    auto r = tickets[i].get();
    ASSERT_TRUE(r.ok());
    ASSERT_EQ(r.value().tokens.size(), 1 + i % 4);
    for (size_t j = 0; j < r.value().tokens.size(); ++j) {
      int token = std::max_element(scores, scores + 8) - scores;
      ASSERT_EQ(r.value().tokens[j], token);
      if (j + 1 < r.value().tokens.size()) {
        ASSERT_TRUE(serial.decode(token, scores).ok());
      }
    }
  }
}
TEST(Server, Admission) {
  Config cfg{5, 4, 2, 1, 8};
  auto make = [&] {
    return PagedDecoder::create(cfg, fixture_weights(), {5}, 1, 2).take();
  };
  EXPECT_THROW(Server(make(), 2, 1), std::invalid_argument);
  Server server(make(), 1, 1);
  EXPECT_EQ(server.submit({1}, 3).status().code, Code::OOM);
  EXPECT_TRUE(server.submit({1}, 2).take().get().ok());
}
