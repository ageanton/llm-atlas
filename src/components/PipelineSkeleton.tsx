import { useEffect, useRef } from 'react';
import { PIPELINE_SECTIONS, type PipelineSection } from '../content/sections';

interface PipelineSkeletonProps {
  activeSectionId: number;
  onSelectSection: (sectionId: number) => void;
  onMinimize: () => void;
}

const RUNTIME_PARTS: { part: 'I' | 'II' | 'III'; heading: string }[] = [
  { part: 'I', heading: 'Part I · Entering' },
  { part: 'II', heading: 'Part II · Transformer Stack' },
  { part: 'III', heading: 'Part III · Leaving' },
];

export function PipelineSkeleton({
  activeSectionId,
  onSelectSection,
  onMinimize,
}: PipelineSkeletonProps) {
  const activeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    activeBtnRef.current?.scrollIntoView({
      block: 'nearest',
      behavior: 'smooth',
    });
  }, [activeSectionId]);

  const offlineSections = PIPELINE_SECTIONS.filter((s) => s.part === 'IV');

  const renderNode = (s: PipelineSection, showStem: boolean) => {
    const isCurrent = s.id === activeSectionId;
    return (
      <div key={s.id} className="skel-step">
        {showStem && <div className="skel-stem" aria-hidden="true" />}
        <button
          ref={isCurrent ? activeBtnRef : undefined}
          type="button"
          className={`skel-node ${isCurrent ? 'is-current' : ''}`}
          onClick={() => onSelectSection(s.id)}
          aria-current={isCurrent ? 'step' : undefined}
        >
          <span className="skel-num mono">
            {String(s.id).padStart(2, '0')}
          </span>
          <span className="skel-meta">
            <span className="skel-title">{s.shortTitle}</span>
            <span className="skel-sub mono">{s.pipelineLabel}</span>
          </span>
        </button>
      </div>
    );
  };

  return (
    <aside className="skeleton-pane" aria-label="LLM Architecture Skeleton">
      <div className="skeleton-bar">
        <div className="skeleton-bar-title">
          <span className="skeleton-heading">LLM Skeleton</span>
          <span className="mono skeleton-count">17 steps</span>
        </div>
        <button
          type="button"
          className="pane-min-btn"
          onClick={onMinimize}
          title="Minimize LLM skeleton"
          aria-label="Minimize LLM skeleton"
        >
          ⟩
        </button>
      </div>

      <nav className="skeleton-scroll" aria-label="17-step LLM pipeline">
        <div className="skel-terminal mono">USER INPUT</div>

        {RUNTIME_PARTS.map((group) => {
          const items = PIPELINE_SECTIONS.filter((s) => s.part === group.part);
          return (
            <div key={group.part} className="skel-group">
              <div className="skel-stem" aria-hidden="true" />
              <div className="skel-part-label">{group.heading}</div>
              {items.map((s) => renderNode(s, true))}
            </div>
          );
        })}

        <div className="skel-stem" aria-hidden="true" />
        <div className="skel-terminal mono">STREAMING TEXT → USER</div>

        <div className="skel-offline-block">
          <div className="skel-part-label">Part IV · Offline Training</div>
          <div className="skel-offline-list">
            {offlineSections.map((s) => renderNode(s, false))}
          </div>
        </div>
      </nav>
    </aside>
  );
}
