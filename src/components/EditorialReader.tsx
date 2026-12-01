import { Fragment, useEffect, useRef, type ReactNode } from 'react';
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
  onMinimize: () => void;
}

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
  onMinimize,
}: EditorialReaderProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = 0;
  }, [section.id]);

  const prevSec = PIPELINE_SECTIONS.find((s) => s.id === section.id - 1);
  const nextSec = PIPELINE_SECTIONS.find((s) => s.id === section.id + 1);

  return (
    <aside className="reader-pane" aria-label="LLM Textbook Reader">
      <div className="reader-bar">
        <div className="reader-bar-left">
          <button
            type="button"
            className="pane-min-btn"
            onClick={onMinimize}
            title="Minimize textbook pane"
            aria-label="Minimize textbook pane"
          >
            ⟨
          </button>
          <span className="mono reader-sec-badge">
            {String(section.id).padStart(2, '0')} / 17
          </span>
        </div>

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

      <div ref={scrollRef} className="reader-scroll">
        <article className="editorial-article" aria-live="polite">
          <header className="ed-header">
            <div className="ed-part mono">
              Part {section.part} · {section.partTitle}
            </div>
            <h1 className="ed-title">{section.title}</h1>
            {tokenThread && <div className="ed-thread mono">{tokenThread}</div>}
          </header>

          <div className="ed-prose">
            {section.prose[edition].map((block, i) => {
              const trimmed = block.trim();
              const isBullet =
                trimmed.startsWith('•') || trimmed.startsWith('- ');
              const clean = isBullet
                ? trimmed.replace(/^[•-]\s*/, '')
                : block;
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
      </div>
    </aside>
  );
}
