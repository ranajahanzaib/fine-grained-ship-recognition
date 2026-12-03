import { SampleGallery } from "@/components/sample-gallery";
export const dynamic = "force-dynamic";
export default function Samples() {
  return (
    <div className="page">
      <div className="eyebrow">Workspace / image inspection</div>
      <div className="heading">
        <div>
          <h1>Sample explorer</h1>
          <p>
            Search local SAR chips and inspect their normalized intensity
            derivatives and source metadata.
          </p>
        </div>
      </div>
      <section className="panel">
        <div className="panelhead">
          <div>
            <div className="paneltitle">SAR sample gallery</div>
            <div className="panelsub">
              Original TIFF files remain unchanged; gray thumbnails are
              generated separately.
            </div>
          </div>
        </div>
        <div className="panelbody">
          <SampleGallery />
        </div>
      </section>
    </div>
  );
}
