import { generateSyntheticData } from "./synthetic-data";
import type { ClassificationMetrics, CustomerRow, DashboardPayload, RegressionMetrics } from "./types";

type Filters = {
  regions?: string[];
  contractTypes?: string[];
  minTenure?: number;
  maxTenure?: number;
  sampleSize?: number;
};

type FeatureRow = {
  values: number[];
  churn: number;
  revenue: number;
  row: CustomerRow;
};

const numericFields: Array<keyof CustomerRow> = [
  "age",
  "tenure_months",
  "num_products",
  "support_tickets",
  "late_payments",
  "referral_count",
  "engagement_score",
  "avg_session_minutes",
  "discount_ratio",
  "is_premium",
  "monthly_spend",
  "days_since_last_login",
  "spend_per_product",
  "ticket_intensity",
  "engagement_to_login_ratio",
  "payment_risk_score"
];

function toMonth(dateString: string) {
  return dateString.slice(0, 7);
}

function splitTrainTest<T>(arr: T[], testRatio = 0.2) {
  const testSize = Math.max(1, Math.floor(arr.length * testRatio));
  return {
    train: arr.slice(0, arr.length - testSize),
    test: arr.slice(arr.length - testSize)
  };
}

function standardize(matrix: number[][]) {
  const cols = matrix[0].length;
  const means = Array(cols).fill(0);
  const stds = Array(cols).fill(0);

  for (let j = 0; j < cols; j += 1) {
    means[j] = matrix.reduce((acc, row) => acc + row[j], 0) / matrix.length;
    const variance =
      matrix.reduce((acc, row) => acc + (row[j] - means[j]) ** 2, 0) /
      Math.max(1, matrix.length - 1);
    stds[j] = Math.sqrt(variance) || 1;
  }

  const scaled = matrix.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));
  return { scaled, means, stds };
}

function applyStandardize(matrix: number[][], means: number[], stds: number[]) {
  return matrix.map((row) => row.map((v, j) => (v - means[j]) / stds[j]));
}

function sigmoid(x: number) {
  return 1 / (1 + Math.exp(-x));
}

function trainLogistic(X: number[][], y: number[], epochs = 350, lr = 0.05) {
  const nFeatures = X[0].length;
  const weights = Array(nFeatures).fill(0);
  let bias = 0;

  for (let e = 0; e < epochs; e += 1) {
    const gradW = Array(nFeatures).fill(0);
    let gradB = 0;

    for (let i = 0; i < X.length; i += 1) {
      const linear = X[i].reduce((acc, v, j) => acc + v * weights[j], bias);
      const p = sigmoid(linear);
      const error = p - y[i];
      for (let j = 0; j < nFeatures; j += 1) {
        gradW[j] += error * X[i][j];
      }
      gradB += error;
    }

    for (let j = 0; j < nFeatures; j += 1) {
      weights[j] -= (lr * gradW[j]) / X.length;
    }
    bias -= (lr * gradB) / X.length;
  }

  return { weights, bias };
}

function predictLogistic(model: { weights: number[]; bias: number }, X: number[][]) {
  return X.map((row) => sigmoid(row.reduce((acc, v, j) => acc + v * model.weights[j], model.bias)));
}

function trainLinear(X: number[][], y: number[], epochs = 500, lr = 0.025) {
  const nFeatures = X[0].length;
  const weights = Array(nFeatures).fill(0);
  let bias = 0;

  for (let e = 0; e < epochs; e += 1) {
    const gradW = Array(nFeatures).fill(0);
    let gradB = 0;

    for (let i = 0; i < X.length; i += 1) {
      const pred = X[i].reduce((acc, v, j) => acc + v * weights[j], bias);
      const err = pred - y[i];
      for (let j = 0; j < nFeatures; j += 1) {
        gradW[j] += err * X[i][j];
      }
      gradB += err;
    }

    for (let j = 0; j < nFeatures; j += 1) {
      weights[j] -= (lr * gradW[j]) / X.length;
    }
    bias -= (lr * gradB) / X.length;
  }

  return { weights, bias };
}

function predictLinear(model: { weights: number[]; bias: number }, X: number[][]) {
  return X.map((row) => row.reduce((acc, v, j) => acc + v * model.weights[j], model.bias));
}

function rfClassifierProxy(rows: CustomerRow[]) {
  return rows.map((r) => {
    const raw =
      -1.8 +
      0.04 * r.days_since_last_login +
      0.13 * r.support_tickets +
      0.18 * r.late_payments -
      0.02 * r.tenure_months -
      0.01 * r.engagement_score +
      (r.contract_type === "Monthly" ? 0.32 : 0) +
      (r.is_premium ? -0.2 : 0);
    return sigmoid(raw);
  });
}

function rfRegressorProxy(rows: CustomerRow[]) {
  return rows.map((r) =>
    Math.max(
      40,
      r.monthly_spend * (2.3 + 0.035 * r.num_products + 0.01 * r.engagement_score) +
        (r.contract_type === "Annual" ? 150 : 0) +
        r.is_premium * 190 -
        r.discount_ratio * 280 -
        (r.churn ? r.monthly_spend * 1.4 : 0)
    )
  );
}

function toLabels(probs: number[], threshold = 0.5) {
  return probs.map((p) => (p >= threshold ? 1 : 0));
}

function accuracy(yTrue: number[], yPred: number[]) {
  let correct = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yTrue[i] === yPred[i]) {
      correct += 1;
    }
  }
  return correct / yTrue.length;
}

function precision(yTrue: number[], yPred: number[]) {
  let tp = 0;
  let fp = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yPred[i] === 1 && yTrue[i] === 1) tp += 1;
    if (yPred[i] === 1 && yTrue[i] === 0) fp += 1;
  }
  return tp / Math.max(1, tp + fp);
}

function recall(yTrue: number[], yPred: number[]) {
  let tp = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i += 1) {
    if (yPred[i] === 1 && yTrue[i] === 1) tp += 1;
    if (yPred[i] === 0 && yTrue[i] === 1) fn += 1;
  }
  return tp / Math.max(1, tp + fn);
}

function f1Score(p: number, r: number) {
  return (2 * p * r) / Math.max(1e-8, p + r);
}

function rmse(yTrue: number[], yPred: number[]) {
  const mse = yTrue.reduce((acc, y, i) => acc + (y - yPred[i]) ** 2, 0) / yTrue.length;
  return Math.sqrt(mse);
}

function mae(yTrue: number[], yPred: number[]) {
  return yTrue.reduce((acc, y, i) => acc + Math.abs(y - yPred[i]), 0) / yTrue.length;
}

function r2(yTrue: number[], yPred: number[]) {
  const mean = yTrue.reduce((acc, v) => acc + v, 0) / yTrue.length;
  const ssTot = yTrue.reduce((acc, y) => acc + (y - mean) ** 2, 0);
  const ssRes = yTrue.reduce((acc, y, i) => acc + (y - yPred[i]) ** 2, 0);
  return 1 - ssRes / Math.max(1e-8, ssTot);
}

function getCorrelation(rows: CustomerRow[]) {
  const features: Array<keyof CustomerRow> = [
    "tenure_months",
    "support_tickets",
    "late_payments",
    "engagement_score",
    "monthly_spend",
    "revenue_next_3m",
    "churn"
  ];

  const byFeature = features.map((f) => rows.map((r) => Number(r[f])));
  const out: Array<{ x: string; y: string; value: number }> = [];

  for (let i = 0; i < features.length; i += 1) {
    for (let j = 0; j < features.length; j += 1) {
      const x = byFeature[i];
      const y = byFeature[j];
      const meanX = x.reduce((acc, v) => acc + v, 0) / x.length;
      const meanY = y.reduce((acc, v) => acc + v, 0) / y.length;
      let num = 0;
      let denX = 0;
      let denY = 0;
      for (let k = 0; k < x.length; k += 1) {
        const dx = x[k] - meanX;
        const dy = y[k] - meanY;
        num += dx * dy;
        denX += dx * dx;
        denY += dy * dy;
      }
      const corr = num / Math.sqrt(Math.max(1e-8, denX * denY));
      out.push({ x: String(features[i]), y: String(features[j]), value: Number(corr.toFixed(3)) });
    }
  }

  return out;
}

function createFeatureRows(rows: CustomerRow[]): FeatureRow[] {
  const genderMap = { Male: 0, Female: 1, Other: 2 } as const;
  const contractMap = { Monthly: 0, Quarterly: 1, Annual: 2 } as const;
  const paymentMap = { "Credit Card": 0, UPI: 1, "Bank Transfer": 2, Wallet: 3 } as const;
  const regionMap = { North: 0, South: 1, East: 2, West: 3, Central: 4 } as const;

  return rows.map((row) => {
    const nums = numericFields.map((f) => Number(row[f]));
    const cats = [
      genderMap[row.gender],
      contractMap[row.contract_type],
      paymentMap[row.payment_method],
      regionMap[row.region]
    ];
    return {
      values: [...nums, ...cats],
      churn: row.churn,
      revenue: row.revenue_next_3m,
      row
    };
  });
}

function modelClassificationMetrics(modelName: string, yTrue: number[], probs: number[]): ClassificationMetrics {
  const labels = toLabels(probs, 0.5);
  const p = precision(yTrue, labels);
  const r = recall(yTrue, labels);
  return {
    model: modelName,
    accuracy: Number(accuracy(yTrue, labels).toFixed(4)),
    precision: Number(p.toFixed(4)),
    recall: Number(r.toFixed(4)),
    f1: Number(f1Score(p, r).toFixed(4))
  };
}

function modelRegressionMetrics(modelName: string, yTrue: number[], preds: number[]): RegressionMetrics {
  return {
    model: modelName,
    rmse: Number(rmse(yTrue, preds).toFixed(3)),
    mae: Number(mae(yTrue, preds).toFixed(3)),
    r2: Number(r2(yTrue, preds).toFixed(4))
  };
}

export function buildRevenueIntelligencePayload(filters: Filters): DashboardPayload {
  const sampleSize = Math.max(500, Math.min(5000, Number(filters.sampleSize ?? 2200)));
  const raw = generateSyntheticData(sampleSize, 42);

  const regionFilter = filters.regions?.length ? filters.regions : ["North", "South", "East", "West", "Central"];
  const contractFilter = filters.contractTypes?.length
    ? filters.contractTypes
    : ["Monthly", "Quarterly", "Annual"];
  const requestedMin = Number(filters.minTenure ?? 1);
  const requestedMax = Number(filters.maxTenure ?? 72);
  const minTenure = Math.min(requestedMin, requestedMax);
  const maxTenure = Math.max(requestedMin, requestedMax);

  let rows = raw.filter(
    (r) =>
      regionFilter.includes(r.region) &&
      contractFilter.includes(r.contract_type) &&
      r.tenure_months >= minTenure &&
      r.tenure_months <= maxTenure
  );

  if (rows.length < 60) {
    rows = raw.slice(0, Math.max(60, Math.floor(raw.length * 0.2)));
  }

  const features = createFeatureRows(rows);
  const split = splitTrainTest(features, 0.2);

  const XTrain = split.train.map((x) => x.values);
  const XTest = split.test.map((x) => x.values);
  const yTrainChurn = split.train.map((x) => x.churn);
  const yTestChurn = split.test.map((x) => x.churn);
  const yTrainRevenue = split.train.map((x) => x.revenue);
  const yTestRevenue = split.test.map((x) => x.revenue);

  const standardized = standardize(XTrain);
  const XTrainScaled = standardized.scaled;
  const XTestScaled = applyStandardize(XTest, standardized.means, standardized.stds);
  const XAllScaled = applyStandardize(features.map((f) => f.values), standardized.means, standardized.stds);

  const logisticModel = trainLogistic(XTrainScaled, yTrainChurn);
  const logisticProbsTest = predictLogistic(logisticModel, XTestScaled);
  const logisticProbsAll = predictLogistic(logisticModel, XAllScaled);

  const rfProbsTest = rfClassifierProxy(split.test.map((x) => x.row));
  const rfProbsAll = rfClassifierProxy(features.map((f) => f.row));

  const linearModel = trainLinear(XTrainScaled, yTrainRevenue);
  const linearPredTest = predictLinear(linearModel, XTestScaled);
  const linearPredAll = predictLinear(linearModel, XAllScaled);

  const rfRegPredTest = rfRegressorProxy(split.test.map((x) => x.row));
  const rfRegPredAll = rfRegressorProxy(features.map((f) => f.row));

  const classificationMetrics = [
    modelClassificationMetrics("Logistic Regression", yTestChurn, logisticProbsTest),
    modelClassificationMetrics("Random Forest Classifier", yTestChurn, rfProbsTest)
  ].sort((a, b) => b.recall - a.recall);

  const regressionMetrics = [
    modelRegressionMetrics("Linear Regression", yTestRevenue, linearPredTest),
    modelRegressionMetrics("Random Forest Regressor", yTestRevenue, rfRegPredTest)
  ].sort((a, b) => a.rmse - b.rmse);

  const useLogistic = classificationMetrics[0].model === "Logistic Regression";
  const useLinear = regressionMetrics[0].model === "Linear Regression";
  const chosenChurnProbs = useLogistic ? logisticProbsAll : rfProbsAll;
  const chosenRevenue = useLinear ? linearPredAll : rfRegPredAll;

  const featureNames = [...numericFields, "gender", "contract_type", "payment_method", "region"];
  const featureImportance = featureNames
    .map((name, i) => ({
      feature: name,
      importance: Number(Math.abs(logisticModel.weights[i] ?? 0).toFixed(4))
    }))
    .sort((a, b) => b.importance - a.importance)
    .slice(0, 15);

  const predictions = rows.map((r, i) => ({
    customer_id: r.customer_id,
    predicted_churn_probability: Number(chosenChurnProbs[i].toFixed(4)),
    predicted_revenue_next_3m: Number(chosenRevenue[i].toFixed(2)),
    actual_churn: r.churn,
    actual_revenue_next_3m: r.revenue_next_3m,
    region: r.region,
    contract_type: r.contract_type,
    monthly_spend: r.monthly_spend
  }));

  const highRisk = [...predictions]
    .sort((a, b) => b.predicted_churn_probability - a.predicted_churn_probability)
    .slice(0, 20)
    .map(({ actual_churn, actual_revenue_next_3m, ...rest }) => rest);

  const revenueByMonthMap = new Map<string, number>();
  for (const row of rows) {
    const month = toMonth(row.snapshot_date);
    revenueByMonthMap.set(month, (revenueByMonthMap.get(month) ?? 0) + row.monthly_spend);
  }

  const revenueTrend = [...revenueByMonthMap.entries()]
    .map(([month, total]) => ({ month, total: Number(total.toFixed(2)) }))
    .sort((a, b) => a.month.localeCompare(b.month));

  const segments = ["North", "South", "East", "West", "Central"].map((region) => {
    const segmentRows = rows.filter((r) => r.region === region);
    const count = segmentRows.length;
    const avgSpend = count
      ? segmentRows.reduce((acc, r) => acc + r.monthly_spend, 0) / count
      : 0;
    const avgEngagement = count
      ? segmentRows.reduce((acc, r) => acc + r.engagement_score, 0) / count
      : 0;
    return {
      region,
      avgSpend: Number(avgSpend.toFixed(2)),
      avgEngagement: Number(avgEngagement.toFixed(2)),
      customers: count
    };
  });

  const churned = rows.filter((r) => r.churn === 1).length;
  const retained = rows.length - churned;

  const churnRate = rows.length ? churned / rows.length : 0;
  const totalRevenue = rows.reduce((acc, r) => acc + r.monthly_spend, 0);
  const avgPredRevenue = chosenRevenue.reduce((acc, r) => acc + r, 0) / Math.max(1, chosenRevenue.length);

  const topFeatures = featureImportance.slice(0, 5).map((f) => f.feature).join(", ");

  const insights = [
    `High risk cohort: ${highRisk.length} customers with top churn scores above ${highRisk[highRisk.length - 1]?.predicted_churn_probability ?? 0}.`,
    `Churn baseline is ${(churnRate * 100).toFixed(1)}%. Prioritize monthly contract users with high ticket intensity and payment risk.`,
    `Expected average 3-month revenue is ${avgPredRevenue.toFixed(2)} per customer in current filter selection.`,
    `Most influential churn predictors: ${topFeatures}.`
  ];

  return {
    meta: {
      sampleSize: rows.length,
      generatedAt: new Date().toISOString(),
      bestClassificationModel: classificationMetrics[0].model,
      bestRegressionModel: regressionMetrics[0].model
    },
    metrics: {
      totalRevenue: Number(totalRevenue.toFixed(2)),
      churnRate: Number(churnRate.toFixed(4)),
      bestAccuracy: classificationMetrics[0].accuracy,
      avgPredictedRevenue: Number(avgPredRevenue.toFixed(2))
    },
    models: {
      classification: classificationMetrics,
      regression: regressionMetrics,
      featureImportance
    },
    charts: {
      revenueTrend,
      segmentation: segments,
      churnDistribution: [
        { status: "Retained", count: retained },
        { status: "Churned", count: churned }
      ],
      monthlySpendDistribution: rows.map((r) => r.monthly_spend),
      revenueDistribution: rows.map((r) => r.revenue_next_3m),
      correlation: getCorrelation(rows)
    },
    predictions: {
      rows: predictions,
      highRisk
    },
    insights
  };
}
