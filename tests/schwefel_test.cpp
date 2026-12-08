/**
 * @file schwefel_test.cpp
 *
 * ensmallen is free software; you may redistribute it and/or modify it under
 * the terms of the 3-clause BSD license.  You should have received a copy of
 * the 3-clause BSD license along with ensmallen.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#include <ensmallen.hpp>
#include "catch.hpp"

using namespace ens;
using namespace ens::test;

/**
 * Compare Gradient() with a central difference of Evaluate().
 */
void CheckSchwefelGradient(SchwefelFunction& f, const arma::mat& coordinates)
{
  arma::mat gradient;
  f.Gradient(coordinates, gradient);

  const double eps = 1e-6;
  for (size_t i = 0; i < coordinates.n_elem; ++i)
  {
    arma::mat plus = coordinates;
    arma::mat minus = coordinates;
    plus(i) += eps;
    minus(i) -= eps;
    const double finiteDifference =
        (f.Evaluate(plus) - f.Evaluate(minus)) / (2.0 * eps);
    REQUIRE(gradient(i) == Approx(finiteDifference).margin(1e-4));
  }
}

/**
 * The documented Schwefel function is minimized at about 420.9687, with value
 * 0.  Away from that point the value is positive, and the gradient must agree
 * with Evaluate().
 */
TEST_CASE("SchwefelFunctionDocumentedMinimum", "[SchwefelTest]")
{
  SchwefelFunction f(3);
  arma::mat coordinates = f.GetFinalPoint<arma::mat>();

  // 418.9829 is a rounded constant, so the value is only near zero.
  REQUIRE(f.Evaluate(coordinates) == Approx(0.0).margin(1e-3));
  REQUIRE(f.Evaluate(coordinates) >= 0.0);

  coordinates.fill(400.0);
  const double value = f.Evaluate(coordinates);
  // Each coordinate contributes about 53.80, so three coordinates are about
  // 161.41.  The negated implementation returned about -161.41.
  REQUIRE(value == Approx(161.414).epsilon(1e-3));

  CheckSchwefelGradient(f, coordinates);

  // A negative coordinate uses the derivative of sqrt(|x|).
  coordinates(0) = -100.0;
  coordinates(1) = 100.0;
  coordinates(2) = 250.0;
  REQUIRE(f.Evaluate(coordinates) > 0.0);
  CheckSchwefelGradient(f, coordinates);
}

/**
 * One gradient step on the positive side of the minimizer must move toward it
 * and must decrease the objective.
 */
TEST_CASE("SchwefelFunctionDescentDirection", "[SchwefelTest]")
{
  SchwefelFunction f(1);
  arma::mat coordinates(1, 1);
  coordinates(0) = 400.0;

  arma::mat gradient;
  f.Gradient(coordinates, gradient);

  const double before = f.Evaluate(coordinates);
  const arma::mat stepped = coordinates - 0.05 * gradient;

  REQUIRE(stepped(0) > coordinates(0));
  REQUIRE(stepped(0) < 420.9687);
  REQUIRE(f.Evaluate(stepped) < before);
}
