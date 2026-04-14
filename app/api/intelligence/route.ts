import { NextRequest, NextResponse } from "next/server";
import { buildRevenueIntelligencePayload } from "@/lib/intelligence";

export async function GET(req: NextRequest) {
  try {
    const params = req.nextUrl.searchParams;
    const regions = params.getAll("regions");
    const contractTypes = params.getAll("contractTypes");

    const payload = buildRevenueIntelligencePayload({
      regions,
      contractTypes,
      minTenure: Number(params.get("minTenure") ?? 1),
      maxTenure: Number(params.get("maxTenure") ?? 72),
      sampleSize: Number(params.get("sampleSize") ?? 2200)
    });

    return NextResponse.json(payload);
  } catch (error) {
    return NextResponse.json(
      {
        error: "Failed to generate revenue intelligence payload",
        detail: error instanceof Error ? error.message : String(error)
      },
      { status: 500 }
    );
  }
}
