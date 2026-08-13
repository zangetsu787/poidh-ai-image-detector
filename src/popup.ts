/**
 * popup.ts — action popup: shows per-image confidence scores for the active
 * tab, read from chrome.storage.local (written by the service worker). The
 * popup never runs inference and never touches the network.
 */

import type { ModelStatus, TabResult } from './types';
import { RESULTS_STORE_KEY } from './types';

const listEl = document.getElementById('results') as HTMLUListElement;
const statusEl = document.getElementById('status') as HTMLSpanElement;
const refreshBtn = document.getElementById('refresh') as HTMLButtonElement;

function scoreClass(score: number): string {
  if (score >= 0.7) return 'ai';
  if (score <= 0.3) return 'human';
  return 'unknown';
}

function scoreText(score: number): string {
  if (score >= 0.7) return `${Math.round(score * 100)}% AI`;
  if (score <= 0.3) return `${Math.round((1 - score) * 100)}% human`;
  return `${Math.round(score * 100)}%`;
}

function render(results: TabResult[]): void {
  listEl.replaceChildren();
  if (results.length === 0) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = 'No images analyzed on this tab yet.';
    listEl.appendChild(li);
    return;
  }
  for (const r of results) {
    const li = document.createElement('li');
    const score = document.createElement('span');
    score.className = `score ${scoreClass(r.score)}`;
    score.textContent = scoreText(r.score);
    const label = document.createElement('span');
    label.className = 'label';
    label.textContent = r.label || '(untitled)';
    label.title = r.src;
    const dim = document.createElement('span');
    dim.className = 'dim';
    dim.textContent = r.width && r.height ? `${r.width}×${r.height}` : '';
    li.append(score, label, dim);
    listEl.appendChild(li);
  }
}

async function load(): Promise<void> {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab?.id) return;
  const stored = await chrome.storage.local.get(RESULTS_STORE_KEY);
  const byTab = (stored[RESULTS_STORE_KEY] as Record<string, TabResult[]> | undefined) ?? {};
  render(byTab[String(tab.id)] ?? []);
}

async function showModelStatus(): Promise<void> {
  try {
    const status = (await chrome.runtime.sendMessage({ type: 'MODEL_STATUS' })) as ModelStatus | undefined;
    if (status?.state === 'ready') {
      statusEl.textContent = 'model ready';
      statusEl.className = 'ready';
    } else {
      statusEl.textContent = status?.message ?? 'model unavailable';
      statusEl.className = 'error';
    }
  } catch {
    statusEl.textContent = 'service worker offline';
    statusEl.className = 'error';
  }
}

refreshBtn.addEventListener('click', () => {
  void load();
  void showModelStatus();
});

void load();
void showModelStatus();
