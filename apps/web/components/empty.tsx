import { ChartNoAxesCombined, Database, Image } from "lucide-react";
export function Empty({
  kind = "chart",
  title = "No observations available",
  text = "Import and validate the source dataset to populate this analysis.",
}: {
  kind?: "chart" | "data" | "image";
  title?: string;
  text?: string;
}) {
  const Icon =
    kind === "data" ? Database : kind === "image" ? Image : ChartNoAxesCombined;
  return (
    <div className="chartempty">
      <div className="emptyicon">
        <Icon size={18} />
      </div>
      <strong>{title}</strong>
      <span>{text}</span>
    </div>
  );
}
