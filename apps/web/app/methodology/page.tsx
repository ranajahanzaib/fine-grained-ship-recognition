export default function Methodology() {
  return (
    <div className="page">
      <div className="eyebrow">Reference / research protocol</div>
      <div className="heading">
        <div>
          <h1>Methodology</h1>
          <p>
            Research design, assumptions and limits for fine-grained SAR
            recognition.
          </p>
        </div>
      </div>
      <section className="panel">
        <div className="panelhead">
          <div>
            <div className="paneltitle">Dataset and interpretation</div>
            <div className="panelsub">
              FUSAR-Ship 1.0 · Gaofen-3 SAR-AIS matchup chips
            </div>
          </div>
        </div>
        <div className="panelbody info">
          <p>
            FUSAR-Ship contains cropped 512 × 512 GF-3 L1A image chips and
            AIS-associated ship labels. A chip can include nearby vessels or
            other objects. AIS matchups can contain label errors. The published
            dataset profile is a source reference; local records and counts must
            be independently ingested and audited.
          </p>
          <p>
            SAR imagery records coherent microwave backscatter and differs from
            optical photography. The source representation must be inspected
            before transformation. Unless calibration metadata and processing
            are verified, transformed values are described as normalized
            intensity, not sigma-naught or calibrated decibels.
          </p>
          <h3>Evaluation design</h3>
          <p>
            Random chip splits can leak identity or scene context. Evaluation
            should group by vessel where MMSI is available, with pseudonymous
            IDs in derived artifacts, and by scene only when source-scene
            identity is verified. Unknown or missing group membership must be
            reported; scene IDs must never be guessed from chip names.
          </p>
          <p>
            Hierarchical classification should be compared with a flat baseline
            on the same labels, samples and split. Open-set thresholds are fit
            on held-out validation data and evaluated on a separate test
            protocol. Report confidence intervals, class support, calibration
            and failure modes alongside aggregate metrics.
          </p>
          <h3>Known limitations</h3>
          <ul>
            <li>
              FUSAR-Ship does not establish cross-satellite generalization.
            </li>
            <li>
              Some categories may lack enough independent vessels for reliable
              estimates.
            </li>
            <li>Acquisition conditions can be confounded with vessel class.</li>
            <li>
              Chips may contain surrounding objects, so context can influence
              predictions.
            </li>
            <li>
              Unknown recognition flags a mismatch; it does not identify an
              unseen vessel&apos;s true class.
            </li>
            <li>
              High confidence does not guarantee a correct identification.
            </li>
          </ul>
          <p>
            This platform supports historical scientific research. It is not an
            operational maritime tracking or targeting system.
          </p>
          <p>
            Source: Hou et al., “FUSAR-Ship: building a high-resolution SAR-AIS
            matchup dataset of Gaofen-3 for ship detection and recognition,”{" "}
            <i>Science China Information Sciences</i> (2020), DOI:
            10.1007/s11432-019-2772-5.
          </p>
        </div>
      </section>
    </div>
  );
}
