"use client";
import {
  Activity,
  Anchor,
  BookOpen,
  Database,
  FlaskConical,
  LayoutDashboard,
  Network,
  ScanSearch,
} from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
const sections = [
  [
    "WORKSPACE",
    [
      ["/", "Overview", LayoutDashboard],
      ["/dataset", "Dataset observatory", Database],
      ["/samples", "Sample explorer", ScanSearch],
      ["/recognition", "Recognition lab", ScanSearch],
    ],
  ],
  [
    "ANALYSIS",
    [
      ["/taxonomy", "Vessel taxonomy", Network],
      ["/experiments", "Experiments", FlaskConical],
      ["/benchmark", "Model benchmark", Activity],
      ["/hierarchy", "Hierarchy lab", Network],
      ["/open-set", "Open-set lab", Activity],
      ["/feature-space", "Feature-space atlas", Activity],
      ["/conditions", "Acquisition conditions", Activity],
    ],
  ],
  ["REFERENCE", [["/methodology", "Methodology", BookOpen]]],
] as const;
export function Sidebar({ datasetReady = false }: { datasetReady?: boolean }) {
  const path = usePathname();
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brandrow">
          <div className="brandmark">
            <Anchor size={17} />
          </div>
          <div>
            <div className="brandtitle">SAR Vessel Intelligence</div>
            <div className="brandsub">REMOTE SENSING LABORATORY</div>
          </div>
        </div>
      </div>
      {sections.map(([label, items]) => (
        <div key={label}>
          <div className="navlabel">{label}</div>
          {items.map(([href, title, Icon]) => (
            <Link
              key={href}
              className={"navitem " + (path === href ? "active" : "")}
              href={href}
            >
              <Icon size={16} />
              {title}
            </Link>
          ))}
        </div>
      ))}
      <div className="sidefoot">
        <div>
          <span className="statusdot" />
          {datasetReady ? "Local dataset indexed" : "Awaiting local dataset"}
        </div>
        Historical scientific research
        <br />
        FUSAR-Ship · v1.0
      </div>
    </aside>
  );
}
