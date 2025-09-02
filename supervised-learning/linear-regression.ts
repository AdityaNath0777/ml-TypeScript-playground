interface Point { x: number; y: number }

interface LinearRegressionMetrics {
  slope: number;
  yIntercept: number;
  rSquared: number;
}

const df: Point[] = [{ x: 1, y: 2 }, { x: 2, y: 4 }, { x: 3, y: 7 }, { x: 4, y: 9 }, { x: 5, y: 10 }, { x: 6, y: 12 }]

/**
 * slope
 * 
 * m = ( n*sum(xi*yi) - sum(xi)*sum(yi) ) / ( n*sum(x^2) - (sum(x))^2  )
 * 
 * c = ( sum(yi) - m(sum(x)) ) / n
 */

class LinearRegression {
  private m: number | null = null;  // slope
  private c: number | null = null;  // intercept
  private r2: number | null = null; // r squared

  public fit(X: number[], Y: number[]) {
    const n = X.length;

    if (n < 2) {
      throw new Error("Atleast two data points are required to fit Linear Regression Model")
    }

    if (n !== Y.length) {
      throw new Error("The number of X and Y values must be equal");
    }

    let sumX = 0;
    let sumY = 0;
    let sumXY = 0;
    let sumX2 = 0;
    let sumY2 = 0

    for (let i = 0; i < n; ++i) {
      const x = X[i]!;
      const y = Y[i]!;

      sumX += x;
      sumY += y;
      sumXY += x * y;
      sumX2 += x * x;
      sumY2 += y * y;
    }

    let denominator = n * sumX2 - (sumX * sumX);
    if (denominator === 0) {
      throw new Error("The data points are all on a vertical line. Linear Regression is not applicable.")
      /**
       * as slope (tan(q) = not-defined) if deno is zero
       * which is at 1 = 90deg
       * thus implies the data points are actually forming a vertical line
       */
    }

    this.m = (n * sumXY - (sumX * sumY)) / denominator;
    this.c = (sumY - this.m * sumX) / n;

    let ss_total = 0;
    let ss_residual = 0;
    const yMean = sumY / n;

    for (let i = 0; i < n; ++i) {
      const yPredicted = this.predict(X[i]!);

      ss_total = (Y[i]! - yMean) ** 2;
      ss_residual = (Y[i]! - yPredicted) ** 2;
    }

    this.r2 = ss_residual === 0 ? 1 : 1 - (ss_residual / ss_total);
  }

  public predict(x: number): number {
    if (this.m === null || this.c === null) {
      throw new Error("Model has not been trained yet. Call the 'fit' model first to train it")
    }

    return (this.m * x) + this.c;
  }

  public getMetrics(): LinearRegressionMetrics {
    if (this.m === null || this.c === null || this.r2 === null) {
      throw new Error("Model has not been trained yet. Call the 'fit' model first to train it")
    }

    return { slope: this.m, yIntercept: this.c, rSquared: this.r2 }
  }
}



// --- Example Usage ---
const dfX = [1, 2, 3, 4, 5, 76];
const dfY = [2, 4, 6, 8, 10, 130];

try {
  const lrModel = new LinearRegression();

  console.log("Training the linear regression model...");
  lrModel.fit(dfX, dfY);

  const metrics = lrModel.getMetrics();
  console.log("Model successfully trained.");
  console.log(`Slope (m): ${metrics.slope.toFixed(2)}`);
  console.log(`Y-Intercept (c): ${metrics.yIntercept.toFixed(2)}`);
  console.log(`R-squared (R2): ${metrics.rSquared.toFixed(4)}`);

  const predictX = 7;
  const predictedY = lrModel.predict(predictX);
  console.log(`Prediction for x=${predictX}: ${predictedY.toFixed(2)}`);

} catch (error: unknown) {
  console.error(`An error occurred: ${error instanceof Error ? `${error.message}` : ""}`)
}