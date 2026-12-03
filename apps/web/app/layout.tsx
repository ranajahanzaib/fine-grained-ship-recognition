import { Sidebar } from "@/components/sidebar";
import { getIngestReport } from "@/lib/research-data";
import type { Metadata } from "next";
import "./globals.css";
export const dynamic = "force-dynamic";
export const metadata: Metadata = {
  title: "SAR Vessel Intelligence",
  description: "Fine-grained maritime target recognition from SAR imagery.",
};
export default async function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const ingest = await getIngestReport();
  const validTiffs = ingest?.valid_tiffs ?? 0;
  const datasetReady = validTiffs > 0;
  return (
    <html lang="en">
      <body>
        <div className="shell">
          <Sidebar datasetReady={datasetReady} />
          <main className="main">
            <header className="topbar">
              <div className="crumb">
                Research platform{" "}
                <span style={{ margin: "0 8px", color: "#bac2c6" }}>/</span>{" "}
                <b>FUSAR-Ship 1.0</b>
              </div>
              <div className="topactions">
                <span className="datasetpill">
                  {datasetReady
                    ? `LOCAL DATASET · ${validTiffs.toLocaleString()} SAMPLES`
                    : "DATASET NOT IMPORTED"}
                </span>
                <span aria-label="User">●</span>
              </div>
            </header>
            {children}
          </main>
        </div>
      </body>
    </html>
  );
}
