#include "probe.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

#include "config.hpp"

namespace m5 = gufo::models::mistral5;

// GUFO_MISTRAL5_MODEL: the Mistral 5 Nano checkpoint directory.
int main() {
  const char* model = std::getenv("GUFO_MISTRAL5_MODEL");
  if (model == nullptr || *model == '\0') {
    std::cout << "SKIP: GUFO_MISTRAL5_MODEL is not set\n";
    return 77;
  }
  if (!m5::ProbeMistral5(model)) {
    std::string error;
    (void)m5::LoadConfig(model, &error);
    std::cerr << "FAIL: probe rejects " << model << ": " << error << "\n";
    return 1;
  }
  std::string error;
  if (!m5::ResolveMistral5Artifacts(model, &error)) {
    std::cerr << "FAIL: " << error << "\n";
    return 1;
  }
  if (m5::ProbeMistral5(std::string(model) + "/params.json")) {
    std::cerr << "FAIL: probe accepts a file\n";
    return 1;
  }
  std::cout << "mistral5 probe: ok\n";
  return 0;
}
