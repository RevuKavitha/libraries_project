export type CustomerRow = {
  customer_id: number;
  age: number;
  gender: "Male" | "Female" | "Other";
  region: "North" | "South" | "East" | "West" | "Central";
  contract_type: "Monthly" | "Quarterly" | "Annual";
  payment_method: "Credit Card" | "UPI" | "Bank Transfer" | "Wallet";
  tenure_months: number;
  num_products: number;
  support_tickets: number;
  late_payments: number;
  referral_count: number;
  engagement_score: number;
  avg_session_minutes: number;
  discount_ratio: number;
  is_premium: number;
  monthly_spend: number;
  days_since_last_login: number;
  snapshot_date: string;
  churn: 0 | 1;
  revenue_next_3m: number;
  spend_per_product: number;
  ticket_intensity: number;
  engagement_to_login_ratio: number;
  payment_risk_score: number;
};

export type ClassificationMetrics = {
  model: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
};

export type RegressionMetrics = {
  model: string;
  rmse: number;
  mae: number;
  r2: number;
};

export type DashboardPayload = {
  meta: {
    sampleSize: number;
    generatedAt: string;
    bestClassificationModel: string;
    bestRegressionModel: string;
  };
  metrics: {
    totalRevenue: number;
    churnRate: number;
    bestAccuracy: number;
    avgPredictedRevenue: number;
  };
  models: {
    classification: ClassificationMetrics[];
    regression: RegressionMetrics[];
    featureImportance: { feature: string; importance: number }[];
  };
  charts: {
    revenueTrend: { month: string; total: number }[];
    segmentation: { region: string; avgSpend: number; avgEngagement: number; customers: number }[];
    churnDistribution: { status: string; count: number }[];
    monthlySpendDistribution: number[];
    revenueDistribution: number[];
    correlation: { x: string; y: string; value: number }[];
  };
  predictions: {
    rows: Array<{
      customer_id: number;
      predicted_churn_probability: number;
      predicted_revenue_next_3m: number;
      actual_churn: number;
      actual_revenue_next_3m: number;
      region: string;
      contract_type: string;
      monthly_spend: number;
    }>;
    highRisk: Array<{
      customer_id: number;
      predicted_churn_probability: number;
      predicted_revenue_next_3m: number;
      region: string;
      contract_type: string;
      monthly_spend: number;
    }>;
  };
  insights: string[];
};
