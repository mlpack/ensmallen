/**
 * @file de_test.cpp
 * @author Rahul Ganesh Prabhu
 * @author Marcus Edel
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
#include "test_types.hpp"

using namespace ens;
using namespace ens::test;

TEMPLATE_TEST_CASE("DE_LogisticRegressionFunction", "[DE]", ENS_ALL_TEST_TYPES)
{
  DE opt(200, 1000, 0.6, 0.8, 1e-5);
  LogisticRegressionFunctionTest<TestType, arma::Row<size_t>>(
      opt,
      4 * Tolerances<TestType>::LRTrainAcc,
      4 * Tolerances<TestType>::LRTestAcc,
      3);
}

// Counts evaluations to check DE does not re-evaluate its population.
struct DECountingQuadFunction
{
  mutable size_t evaluations = 0;

  template<typename MatType>
  typename MatType::elem_type Evaluate(const MatType& x) const
  {
    ++evaluations;
    const typename MatType::elem_type d0 = x(0) - 3;
    const typename MatType::elem_type d1 = x(1) - 2;
    return d0 * d0 + d1 * d1;
  }
};

TEST_CASE("DE_DoesNotReevaluatePopulation", "[DE]")
{
  DECountingQuadFunction f;
  arma::mat x = arma::zeros(2, 1);
  DE opt(20, 10, 0.6, 0.8, 0.0);
  arma::arma_rng::set_seed(42);
  opt.Optimize(f, x);

  // Initial population plus one mutant evaluation per member per generation.
  REQUIRE(f.evaluations == 220);
}
