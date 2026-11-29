import { Fragment, useState, type ReactNode } from 'react';
import katex from 'katex';
import {
  editionDisplayName,
  PIPELINE_SECTIONS,
  type PipelineSection,
} from '../content/sections';
import type { Edition } from '../state/bookState';
import { MathFormula } from './MathFormula';

const EDITIONS: Edition[] = ['beginner', 'medium', 'advanced'];

interface EditorialReaderProps {
  section: PipelineSection;
  edition: Edition;
  tokenThread: string | null;
  liveRows: { label: string; value: string }[];
  onSelectSection: (sectionId: number) => void;
  onChangeEdition: (edition: Edition) => void;
}

/**
 * Clean lightweight renderer supporting display $$...$$ KaTeX, inline $...$ KaTeX,
 * **bold**, and `inline code` inside textbook paragraphs without raw syntax leaks.
 */
function renderRichText(text: string): ReactNode {
  const trimmed = text.trim();
  if (trimmed.startsWith('$$') && trimmed.endsWith('$$') && trimmed.length > 4) {
    const html = katex.renderToString(trimmed.slice(2, -2).trim(), {
      displayMode: true,
      throwOnError: false,
    });
    return (
      <div
        className="ed-math-display"
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }

  const pattern = /(\$\$[^$]+\$\$|\$[^$]+\$|\*\*[^*]+\*\*|`[^`]+`)/g;
  const parts = text.split(pattern);
  return parts.map((part, idx) => {
    if (part.startsWith('$$') && part.endsWith('$$')) {
      const html = katex.renderToString(part.slice(2, -2), {
        displayMode: true,
        throwOnError: false,
      });
      return (
        <span
          key={idx}
          className="ed-math-display"
          dangerouslySetInnerHTML={{ __html: html }}
        />
      );
    }
    if (part.startsWith('$') && part.endsWith('$') && part.length > 2) {
      const html = katex.renderToString(part.slice(1, -1), {
        displayMode: false,
        throwOnError: false,
      });
      return <span key={idx} dangerouslySetInnerHTML={{ __html: html }} />;
    }
    if (part.startsWith('**') && part.endsWith('**')) {
      return <strong key={idx}>{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code key={idx} className="ed-code mono">
          {part.slice(1, -1)}
        </code>
      );
    }
    return <Fragment key={idx}>{part}</Fragment>;
  });
}

export function EditorialReader({
  section,
  edition,
  tokenThread,
  liveRows,
  onSelectSection,
  onChangeEdition,
}: EditorialReaderProps) {
  const [showPipeline, setShowPipeline] = useState(false);

  const runtimeSections = PIPELINE_SECTIONS.filter((s) => s.part !== 'IV');
  const trainingSections = PIPELINE_SECTIONS.filter((s) => s.part === 'IV');
  const prevSec = PIPELINE_SECTIONS.find((s) => s.id === section.id - 1);
  const nextSec = PIPELINE_SECTIONS.find((s) => s.id === section.id + 1);

  return (
    <aside className="reader-pane" aria-label="LLM Textbook Reader">
      <div className="reader-bar">
        <button
          type="button"
          className={`pipeline-trigger ${showPipeline ? 'is-open' : ''}`}
          onClick={() => setShowPipeline((v) => !v)}
          aria-expanded={showPipeline}
        >
          <span className="mono trigger-num">
            {String(section.id).padStart(2, '0')}/17
          </span>
          <span className="trigger-title">{section.shortTitle}</span>
          <span className="trigger-caret">{showPipeline ? '✕' : '▾'}</span>
        </button>

        <div className="edition-seg" role="group" aria-label="Explanation depth">
          {EDITIONS.map((ed) => (
            <button
              key={ed}
              type="button"
              className={`seg-btn ${edition === ed ? 'is-active' : ''}`}
              onClick={() => onChangeEdition(ed)}
            >
              {editionDisplayName(ed)}
            </button>
          ))}
        </div>
      </div>

      <div className="reader-scroll">
        {showPipeline ? (
          <nav className="pipeline-drawer" aria-label="Complete 17-step LLM pipeline">
            <div className="drawer-section-label">
              Runtime Inference Flow (User → LLM → User)
            </div>
            <div className="pipeline-flow">
              <div className="flow-terminal mono">USER INPUT</div>
              {runtimeSections.map((s) => (
                <div key={s.id} className="flow-step">
                  <div className="flow-line" aria-hidden="true" />
                  <button
                    type="button"
                    className={`flow-node ${s.id === section.id ? 'is-current' : ''}`}
                    onClick={() => {
                      onSelectSection(s.id);
                      setShowPipeline(false);
                    }}
                  >
                    <span className="flow-num mono">
                      {String(s.id).padStart(2, '0')}
                    </span>
                    <span className="flow-meta">
                      <span className="flow-title">{s.shortTitle}</span>
                      <span className="flow-sub mono">{s.pipelineLabel}</span>
                    </span>
                  </button>
                </div>
              ))}
              <div className="flow-line" aria-hidden="true" />
              <div className="flow-terminal mono">STREAMING TEXT → USER</div>
            </div>

            <div className="drawer-section-label" style={{ marginTop: 22 }}>
              Offline Track: Where the Weights Come From
            </div>
            <div className="pipeline-offline">
              {trainingSections.map((s) => (
                <button
                  key={s.id}
                  type="button"
                  className={`flow-node ${s.id === section.id ? 'is-current' : ''}`}
                  onClick={() => {
                    onSelectSection(s.id);
                    setShowPipeline(false);
                  }}
                >
                  <span className="flow-num mono">
                    {String(s.id).padStart(2, '0')}
                  </span>
                  <span className="flow-meta">
                    <span className="flow-title">{s.shortTitle}</span>
                    <span className="flow-sub mono">{s.pipelineLabel}</span>
                  </span>
                </button>
              ))}
            </div>
          </nav>
        ) : (
          <article className="editorial-article" aria-live="polite">
            <header className="ed-header">
              <div className="ed-part mono">
                Part {section.part} · {section.partTitle}
              </div>
              <h1 className="ed-title">{section.title}</h1>
              {tokenThread && (
                <div className="ed-thread mono">{tokenThread}</div>
              )}
            </header>

            <div className="ed-prose">
              {section.prose[edition].map((block, i) => {
                const isBullet = block.trim().startsWith('•') || block.trim().startsWith('- ');
                const clean = isBullet ? block.trim().replace(/^[•-]\s*/, '') : block;
                return isBullet ? (
                  <p key={i} className="ed-bullet">
                    <span className="ed-bullet-mark">—</span>
                    <span>{renderRichText(clean)}</span>
                  </p>
                ) : (
                  <p key={i} className="ed-para">
                    {renderRichText(block)}
                  </p>
                );
              })}
            </div>

            <MathFormula beatId={section.formulaBeat} edition={edition} />

            {liveRows.length > 0 && (
              <section className="ed-telemetry" aria-label="Live measurements">
                <div className="ed-telemetry-head mono">
                  Live on your sentence
                </div>
                <dl className="ed-dl">
                  {liveRows.map((row) => (
                    <div key={row.label} className="ed-dl-row">
                      <dt>{row.label}</dt>
                      <dd className="mono">{row.value}</dd>
                    </div>
                  ))}
                </dl>
              </section>
            )}

            <footer className="ed-footer">
              {prevSec ? (
                <button
                  type="button"
                  className="ed-nav-btn"
                  onClick={() => onSelectSection(prevSec.id)}
                >
                  <span className="ed-nav-dir">← Previous</span>
                  <span className="ed-nav-name">
                    {String(prevSec.id).padStart(2, '0')} · {prevSec.shortTitle}
                  </span>
                </button>
              ) : (
                <span />
              )}

              {nextSec && (
                <button
                  type="button"
                  className="ed-nav-btn is-next"
                  onClick={() => onSelectSection(nextSec.id)}
                >
                  <span className="ed-nav-dir">Next →</span>
                  <span className="ed-nav-name">
                    {String(nextSec.id).padStart(2, '0')} · {nextSec.shortTitle}
                  </span>
                </button>
              )}
            </footer>
          </article>
        )}
      </div>
    </aside>
  );
}
