import type { CustomerRow } from "./types";

class Rng {
  private seed: number;

  constructor(seed = 42) {
    this.seed = seed;
  }

  next() {
    this.seed = (1664525 * this.seed + 1013904223) % 4294967296;
    return this.seed / 4294967296;
  }

  uniform(min: number, max: number) {
    return min + (max - min) * this.next();
  }

  int(min: number, max: number) {
    return Math.floor(this.uniform(min, max + 1));
  }

  normal(mean: number, stdDev: number) {
    const u1 = Math.max(this.next(), 1e-12);
    const u2 = Math.max(this.next(), 1e-12);
    const z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    return mean + z * stdDev;
  }

  choice<T>(items: T[], weights?: number[]) {
    if (!weights) {
      return items[this.int(0, items.length - 1)];
    }
    const total = weights.reduce((acc, v) => acc + v, 0);
    let r = this.uniform(0, total);
    for (let i = 0; i < items.length; i += 1) {
      r -= weights[i];
      if (r <= 0) {
        return items[i];
      }
    }
    return items[items.length - 1];
  }

  poisson(lambda: number) {
    const l = Math.exp(-lambda);
    let p = 1;
    let k = 0;
    while (p > l) {
      k += 1;
      p *= this.next();
    }
    return k - 1;
  }
}

const clip = (value: number, min: number, max?: number) => {
  const lower = Math.max(value, min);
  if (max === undefined) {
    return lower;
  }
  return Math.min(lower, max);
};

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export function generateSyntheticData(sampleSize = 2000, seed = 42): CustomerRow[] {
  const rng = new Rng(seed);
  const now = new Date();
  const records: CustomerRow[] = [];
  const genders: Array<CustomerRow["gender"]> = ["Male", "Female", "Other"];
  const regions: Array<CustomerRow["region"]> = ["North", "South", "East", "West", "Central"];
  const contracts: Array<CustomerRow["contract_type"]> = ["Monthly", "Quarterly", "Annual"];
  const payments: Array<CustomerRow["payment_method"]> = [
    "Credit Card",
    "UPI",
    "Bank Transfer",
    "Wallet"
  ];

  for (let i = 0; i < sampleSize; i += 1) {
    const customerId = 100000 + i;
    const age = rng.int(18, 74);
    const gender = rng.choice(genders, [0.48, 0.49, 0.03]);
    const region = rng.choice(regions);
    const contractType = rng.choice(contracts, [0.56, 0.19, 0.25]);
    const paymentMethod = rng.choice(payments);

    const tenureMonths = rng.int(1, 72);
    const numProducts = rng.int(1, 8);
    const supportTickets = rng.poisson(2.2);
    const latePayments = rng.poisson(1.4);
    const referralCount = rng.poisson(1.1);
    const engagementScore = clip(rng.normal(62, 18), 5, 100);
    const avgSessionMinutes = clip(rng.normal(26, 9), 2, 90);
    const discountRatio = clip(rng.normal(0.12, 0.08), 0, 0.45);

    const isPremium = rng.choice([0, 1], [0.73, 0.27]);
    const monthlySpend = clip(
      rng.normal(120, 35) + isPremium * 65 + (contractType === "Annual" ? 22 : 0) + numProducts * 7,
      25
    );

    const daysSinceLastLogin = clip(rng.normal(9, 7) + supportTickets * 1.4 + latePayments * 2.1, 0, 90);

    const churnLogit =
      -2.1 +
      0.035 * daysSinceLastLogin +
      0.16 * supportTickets +
      0.22 * latePayments -
      0.018 * tenureMonths -
      0.012 * engagementScore -
      0.25 * isPremium +
      (contractType === "Monthly" ? 0.4 : 0);

    const churnProbability = sigmoid(churnLogit);
    const churn = (rng.next() < churnProbability ? 1 : 0) as 0 | 1;

    const revenueNext3m = clip(
      monthlySpend * (2.4 + 0.04 * numProducts + 0.01 * engagementScore) +
        (contractType === "Annual" ? 180 : 0) +
        isPremium * 220 -
        churn * monthlySpend * 1.8 -
        discountRatio * 300 +
        rng.normal(0, 85),
      60
    );

    const snapshotDate = new Date(now);
    snapshotDate.setDate(snapshotDate.getDate() - rng.int(0, 359));

    const spendPerProduct = monthlySpend / Math.max(1, numProducts);
    const ticketIntensity = supportTickets / Math.max(1, tenureMonths);
    const engagementToLoginRatio = engagementScore / (daysSinceLastLogin + 1);
    const paymentRiskScore = latePayments * (1 + discountRatio);

    records.push({
      customer_id: customerId,
      age,
      gender,
      region,
      contract_type: contractType,
      payment_method: paymentMethod,
      tenure_months: tenureMonths,
      num_products: numProducts,
      support_tickets: supportTickets,
      late_payments: latePayments,
      referral_count: referralCount,
      engagement_score: Number(engagementScore.toFixed(2)),
      avg_session_minutes: Number(avgSessionMinutes.toFixed(2)),
      discount_ratio: Number(discountRatio.toFixed(3)),
      is_premium: isPremium,
      monthly_spend: Number(monthlySpend.toFixed(2)),
      days_since_last_login: Number(daysSinceLastLogin.toFixed(1)),
      snapshot_date: snapshotDate.toISOString().slice(0, 10),
      churn,
      revenue_next_3m: Number(revenueNext3m.toFixed(2)),
      spend_per_product: Number(spendPerProduct.toFixed(2)),
      ticket_intensity: Number(ticketIntensity.toFixed(3)),
      engagement_to_login_ratio: Number(engagementToLoginRatio.toFixed(3)),
      payment_risk_score: Number(paymentRiskScore.toFixed(3))
    });
  }

  return records;
}
