"use client";

import { FormEvent, useMemo, useState } from "react";

const MIN_CHARS = 40;
const MAX_CHARS = 5000;
const SAMPLE =
  "Text watermarks can be embedded in the statistical choices made during language generation. A quality-preserving rewrite changes those surface-level choices while keeping the underlying claims, names, numbers, and caveats intact.";

type RewriteResult = {
  rewritten: string;
  verificationStatus: "unverified";
  quality: { overall: number; meaning: number; fluency: number };
};

function scoreLabel(value: number) {
  return `${Math.round(value * 100)}%`;
}

export default function Home() {
  const [source, setSource] = useState("");
  const [result, setResult] = useState<RewriteResult | null>(null);
  const [error, setError] = useState("");
  const [phase, setPhase] = useState<"idle" | "rewriting" | "judging">("idle");
  const [copied, setCopied] = useState(false);

  const isBusy = phase !== "idle";
  const remaining = MAX_CHARS - source.length;
  const canSubmit = source.trim().length >= MIN_CHARS && source.length <= MAX_CHARS && !isBusy;
  const progress = useMemo(() => {
    if (phase === "rewriting") return 46;
    if (phase === "judging") return 82;
    if (result) return 100;
    return 0;
  }, [phase, result]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSubmit) return;

    setError("");
    setResult(null);
    setCopied(false);
    setPhase("rewriting");

    const judgeTimer = window.setTimeout(() => setPhase("judging"), 2500);
    try {
      const response = await fetch("/api/rewrite", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: source }),
      });
      const payload = (await response.json()) as RewriteResult & { error?: string };
      if (!response.ok) throw new Error(payload.error || "The rewrite could not be completed.");
      setResult(payload);
    } catch (requestError) {
      setError(requestError instanceof Error ? requestError.message : "The rewrite could not be completed.");
    } finally {
      window.clearTimeout(judgeTimer);
      setPhase("idle");
    }
  }

  async function copyResult() {
    if (!result) return;
    await navigator.clipboard.writeText(result.rewritten);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  }

  function downloadResult() {
    if (!result) return;
    const blob = new Blob([result.rewritten], { type: "text/plain;charset=utf-8" });
    const href = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = href;
    anchor.download = "rewritten-text.txt";
    anchor.click();
    URL.revokeObjectURL(href);
  }

  return (
    <main>
      <nav className="nav shell" aria-label="Primary navigation">
        <a className="brand" href="#top" aria-label="Signal Shift home">
          <span className="brand-mark" aria-hidden="true">S</span>
          <span>Signal Shift</span>
        </a>
        <div className="nav-links">
          <a href="#method">Method</a>
          <a href="#privacy">Privacy</a>
          <a href="#faq">FAQ</a>
          <a href="https://github.com/tristancouvares/text-watermark-remover" target="_blank" rel="noreferrer">GitHub ↗</a>
        </div>
      </nav>

      <section id="top" className="hero shell">
        <div className="hero-copy">
          <p className="eyebrow"><span /> Open-source watermark research</p>
          <h1>Rewrite the signal.<br /><em>Keep the substance.</em></h1>
          <p className="lede">
            A quality-gated text rewriter inspired by research on the limits of reliable text watermarking.
            It changes surface form, then checks meaning and fluency before returning anything.
          </p>
          <div className="hero-notes" aria-label="Product details">
            <span>Server-side key</span><span>No text history</span><span>Open source</span>
          </div>
        </div>

        <div className="tool-card">
          <div className="tool-heading">
            <div>
              <p className="tool-kicker">Quick rewrite</p>
              <h2>Paste your text</h2>
            </div>
            <span className="mode-pill">QUALITY GATE ON</span>
          </div>

          <form onSubmit={handleSubmit}>
            <label className="sr-only" htmlFor="source-text">Text to rewrite</label>
            <textarea
              id="source-text"
              value={source}
              onChange={(event) => {
                setSource(event.target.value);
                setResult(null);
                setError("");
              }}
              placeholder="Paste at least 40 characters here…"
              minLength={MIN_CHARS}
              maxLength={MAX_CHARS}
              spellCheck="true"
            />
            <div className="input-meta">
              <button type="button" className="text-button" onClick={() => setSource(SAMPLE)}>Load example</button>
              <span className={remaining < 200 ? "limit-warning" : ""}>{source.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}</span>
            </div>

            <button className="primary-button" type="submit" disabled={!canSubmit}>
              {isBusy ? (phase === "judging" ? "Checking fidelity…" : "Rewriting…") : "Rewrite text"}
              <span aria-hidden="true">↗</span>
            </button>
          </form>

          {(isBusy || result) && (
            <div className="progress-wrap" aria-live="polite">
              <div className="progress-label"><span>{isBusy ? "Processing securely" : "Quality gate passed"}</span><span>{progress}%</span></div>
              <div className="progress-track"><span style={{ width: `${progress}%` }} /></div>
            </div>
          )}

          {error && <p className="error" role="alert">{error}</p>}

          {result && (
            <section className="result" aria-live="polite">
              <div className="result-heading">
                <span className="status-badge">Rewritten · unverified</span>
                <span className="quality-score">Quality {scoreLabel(result.quality.overall)}</span>
              </div>
              <p className="result-text">{result.rewritten}</p>
              <div className="result-actions">
                <button type="button" onClick={copyResult}>{copied ? "Copied" : "Copy text"}</button>
                <button type="button" onClick={downloadResult}>Download .txt</button>
              </div>
              <p className="verification-note">
                “Rewritten” is not “watermark removed.” Verification requires a detector for the original watermark scheme.
              </p>
            </section>
          )}

          {!result && !error && !isBusy && (
            <div className="honesty-note">
              <span aria-hidden="true">◇</span>
              <p><strong>Honest by design.</strong> This tool never claims success without a compatible detector.</p>
            </div>
          )}
        </div>
      </section>

      <section className="signal-strip" aria-label="How the web tool processes text">
        <div className="shell strip-grid">
          <p><span>01</span> Surface-form rewrite</p>
          <p><span>02</span> Structured fidelity score</p>
          <p><span>03</span> Fail-closed quality gate</p>
          <p><span>04</span> Unverified result label</p>
        </div>
      </section>

      <section id="method" className="section shell">
        <div className="section-intro">
          <p className="eyebrow"><span /> The method</p>
          <h2>One rewrite. Two safeguards.</h2>
          <p>The web version is a fast, bounded path through the project—not a substitute for the detector-aware research CLI.</p>
        </div>
        <div className="method-grid">
          <article>
            <span className="step-number">01</span>
            <h3>Rewrite</h3>
            <p>The model varies wording and sentence shape while being instructed to preserve facts, names, numbers, language, and caveats.</p>
          </article>
          <article>
            <span className="step-number">02</span>
            <h3>Judge</h3>
            <p>A separate structured-output pass scores semantic fidelity and fluency. The server recomputes the overall score itself.</p>
          </article>
          <article>
            <span className="step-number">03</span>
            <h3>Fail closed</h3>
            <p>Invalid scores, weak fidelity, extreme length changes, or unchanged output are rejected instead of quietly presented as success.</p>
          </article>
        </div>
      </section>

      <section className="research-band">
        <div className="shell research-grid">
          <div>
            <p className="eyebrow light"><span /> Technical basis</p>
            <h2>Watermarks live in distributions. Rewriting perturbs them.</h2>
          </div>
          <div>
            <p>
              The project is inspired by the conditional impossibility result in <em>Watermarks in the Sand</em>:
              under specific quality and perturbation assumptions, reliable text watermarking is fundamentally fragile.
              The full Python CLI implements the project’s research-oriented random-walk mode.
            </p>
            <div className="research-links">
              <a href="https://arxiv.org/abs/2311.04378" target="_blank" rel="noreferrer">Read the paper ↗</a>
              <a href="https://github.com/tristancouvares/text-watermark-remover#readme" target="_blank" rel="noreferrer">Run the full CLI ↗</a>
            </div>
          </div>
        </div>
      </section>

      <section id="privacy" className="section shell privacy-grid">
        <div className="section-intro">
          <p className="eyebrow"><span /> Privacy</p>
          <h2>Your text is processed, not collected.</h2>
        </div>
        <div className="privacy-list">
          <article><span>NO HISTORY</span><p>Submitted text and generated text are not written to the application database.</p></article>
          <article><span>NO BROWSER KEY</span><p>The model credential stays on the server and is never shipped to client-side JavaScript.</p></article>
          <article><span>MINIMAL ABUSE DATA</span><p>Rate limiting stores only a salted hash and request count—not your text or raw address.</p></article>
          <article><span>PROVIDER TRANSIT</span><p>Your text is sent to xAI to perform the rewrite and quality check. Avoid submitting secrets or regulated data.</p></article>
        </div>
      </section>

      <section id="faq" className="section faq shell">
        <div className="section-intro">
          <p className="eyebrow"><span /> FAQ</p>
          <h2>Straight answers.</h2>
        </div>
        <div className="faq-list">
          <details><summary>Does this guarantee a watermark is removed?<span>+</span></summary><p>No. A changed text can still trigger a detector. Only before-and-after checks using the correct detector can verify removal.</p></details>
          <details><summary>How is this different from a normal paraphraser?<span>+</span></summary><p>The candidate is scored through a strict structured-output quality gate, deterministic sanity checks run on the server, and uncertain outcomes are labeled plainly.</p></details>
          <details><summary>Is the web version the full research pipeline?<span>+</span></summary><p>No. It is a bounded quick rewrite. The open-source CLI includes paper mode, multi-chunk walks, configurable detector backends, and reproducible local runs.</p></details>
          <details><summary>What should I use it for?<span>+</span></summary><p>Use it for authorized research, testing, and editing. Do not use it to misrepresent authorship, evade academic rules, or violate a platform’s terms.</p></details>
        </div>
      </section>

      <footer>
        <div className="shell footer-grid">
          <div><a className="brand footer-brand" href="#top"><span className="brand-mark">S</span><span>Signal Shift</span></a><p>Open research, careful claims.</p></div>
          <div className="footer-links"><a href="#method">Method</a><a href="#privacy">Privacy</a><a href="https://github.com/tristancouvares/text-watermark-remover" target="_blank" rel="noreferrer">Source code ↗</a></div>
          <p className="footer-meta">Web quick mode · v0.3.0<br />Built around explicit uncertainty.</p>
        </div>
      </footer>
    </main>
  );
}
