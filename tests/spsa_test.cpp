/**
 * @file spsa_test.cpp
 * @author N Rajiv Vaidyanathan
 * @author Marcus Edel
 *
 * Test file for the SPSA optimizer.
 *
 * ensmallen is free software; you may redistribute it and/or modify it under
 * the terms of the 3-clause BSD license.  You should have received a copy of
 * the 3-clause BSD license along with ensmallen.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#if defined(ENS_USE_COOT)
  #include <armadillo>
  #include <bandicoot>
#endif
#include <ensmallen.hpp>
#include "catch.hpp"
#include "test_function_tools.hpp"

using namespace arma;
using namespace ens;
using namespace ens::test;

TEMPLATE_TEST_CASE("SPSA_SphereFunction", "[SPSA]", ENS_ALL_TEST_TYPES)
{
  SPSA optimizer(0.1, 0.102, 0.16, 0.3, 100000, 0);
  FunctionTest<SphereFunction, TestType>(
      optimizer,
      Tolerances<TestType>::LargeObj,
      Tolerances<TestType>::LargeCoord);
}

TEMPLATE_TEST_CASE("SPSA_MatyasFunction", "[SPSA]", ENS_ALL_TEST_TYPES)
{
  SPSA optimizer(0.1, 0.102, 0.16, 0.3, 100000, 0);
  FunctionTest<MatyasFunction, TestType>(
      optimizer,
      Tolerances<TestType>::LargeObj,
      Tolerances<TestType>::LargeCoord);
}

// We don't test on FP16 because SPSA computes a number of values that are too
// large to be represented.
TEMPLATE_TEST_CASE("SPSA_LogisticRegressionFunction", "[SPSA]", ENS_TEST_TYPES)
{
  // We allow many trials, because SPSA is definitely not guaranteed to
  // converge.
  SPSA optimizer(0.5, 0.102, 0.002, 0.3, 5000, 1e-8);
  LogisticRegressionFunctionTest<TestType>(
      optimizer,
      Tolerances<TestType>::LRTrainAcc,
      Tolerances<TestType>::LRTestAcc,
      25);
}

// f(x) = (x - 5)^2 - 25, with f(10) = 0 (optimum -25 at x=5).
struct SPSAZeroObjectiveFunction
{
  template<typename MatType>
  typename MatType::elem_type Evaluate(const MatType& x) const
  {
    const typename MatType::elem_type d = x(0) - 5;
    return d * d - 25;
  }
};

TEST_CASE("SPSA_DoesNotStopAtZeroObjective", "[SPSA]")
{
  // Ensure that the optimizer doesn't accidentally terminate at the first
  // iteration for an objective that starts at 0.
  const double alpha = 0.602;
  SPSA optimizer(alpha, 0.101, std::pow(2.0, alpha) / 3.0, 0.3, 1000, 1e-5);

  SPSAZeroObjectiveFunction f;
  arma::mat x(1, 1);
  x(0) = 20.0;
  arma::arma_rng::set_seed(42);

  const double objective = optimizer.Optimize(f, x);

  REQUIRE(x(0) == Approx(5.0).margin(0.1));
  REQUIRE(objective == Approx(-25.0).margin(0.1));
}
