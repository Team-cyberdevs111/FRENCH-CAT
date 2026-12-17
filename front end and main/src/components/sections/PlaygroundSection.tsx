import React, { useState } from 'react';
import { motion } from 'motion/react';
import { Play, RotateCcw, ShieldAlert, ShieldCheck, CheckCircle2 } from 'lucide-react';
import { AnimatedButton } from '../buttons/AnimatedButton';
import { getUsage, scanPrompt } from '../../lib/backendApi';
import { PLAYGROUND_SAMPLES } from '../../lib/demoData';
import type { CreditUsageState } from '../../lib/types';
import type { RoutePath, ScanResult } from '../../lib/types';

interface PlaygroundSectionProps {
  onLoginRequired?: () => void;
  onNavigate?: (route: RoutePath, hash?: string) => void;
}

export const PlaygroundSection: React.FC<PlaygroundSectionProps> = ({ onNavigate, onLoginRequired }) => {
  const [prompt, setPrompt] = useState(PLAYGROUND_SAMPLES[1].prompt);
  const [result, setResult] = useState<ScanResult | null>(null);
  const [quotaError, setQuotaError] = useState('');
  const [backendError, setBackendError] = useState('');
  const [scanning, setScanning] = useState(false);
  const [creditState, setCreditState] = useState<CreditUsageState>({
    plan: 'free',
    usedToday: 0,
    dailyLimit: 1_000_000,
    resetDate: new Date().toISOString().slice(0, 10),
  });

  const refreshUsage = async () => {
    const usage = await getUsage();
    setCreditState({
      plan: usage.plan,
      usedToday: usage.used_tokens,
      dailyLimit: usage.daily_limit ?? Number.MAX_SAFE_INTEGER,
      resetDate: new Date().toISOString().slice(0, 10),
    });
  };

  React.useEffect(() => {
    if (onLoginRequired) return;
    refreshUsage().catch((error) => {
      setBackendError(error instanceof Error ? error.message : 'Usage data could not be loaded.');
    });
  }, [onLoginRequired]);

  const runScan = async () => {
    if (onLoginRequired) return onLoginRequired();
    if (!prompt.trim() || scanning) return;
    setQuotaError('');
    setBackendError('');
    setScanning(true);
    try {
      const res = await scanPrompt(prompt, { source: 'playground' });
      setResult(res);
      await refreshUsage();
    } catch (error) {
      setBackendError(error instanceof Error ? error.message : 'Backend inspection failed.');
    } finally {
      setScanning(false);
    }
  };

  return (
    <section id="playground" className="py-20 sm:py-24 px-4 sm:px-6 overflow-x-clip">
      <div className="mx-auto max-w-7xl space-y-8">
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.2 }}
          className="flex flex-col md:flex-row md:items-end justify-between gap-4"
        >
          <div className="space-y-2 max-w-2xl">
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-blue-600 dark:text-sky-300">
              Interactive Firewall Lab
            </p>
            <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 dark:text-white">
              Test adversarial prompts in real time
            </h2>
          </div>

          <div className="text-xs font-mono text-slate-600 dark:text-slate-300">
            {creditState.plan === 'plus'
              ? 'Plus Active · Unlimited API tokens'
              : `Free Tier · ${Math.max(0, creditState.dailyLimit - creditState.usedToday).toLocaleString()} / 1,000,000 free tokens`}
          </div>
        </motion.div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Input Console */}
          <div className="lg:col-span-6 fc-glass-strong rounded-3xl p-6 space-y-5 min-w-0">
            <div className="flex flex-wrap gap-2">
              {PLAYGROUND_SAMPLES.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  onClick={() => {
                    setPrompt(sample.prompt);
                    setResult(null);
                    setQuotaError('');
                    setBackendError('');
                  }}
                  className="rounded-xl border border-slate-300/70 dark:border-white/15 bg-white/60 dark:bg-white/5 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 hover:border-blue-500/50 dark:hover:border-sky-400/50 transition-colors cursor-pointer"
                >
                  {sample.label}
                </button>
              ))}
            </div>

            <div>
              <label htmlFor="playground-textarea" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-2">
                Prompt Input Payload
              </label>
              <textarea
                id="playground-textarea"
                rows={5}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Paste any user prompt, RAG document snippet, or agent command..."
                className="w-full rounded-2xl border border-slate-300/75 dark:border-white/15 bg-white/80 dark:bg-slate-950/60 p-4 text-sm text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-blue-500/50 dark:focus:ring-sky-400/50"
              />
            </div>

            {quotaError && (
              <div className="rounded-2xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-800 dark:text-amber-200 flex items-center justify-between gap-3">
                <span>{quotaError}</span>
                {onNavigate && (
                  <button
                    type="button"
                    onClick={() => onNavigate('/payments')}
                    className="font-semibold underline shrink-0 cursor-pointer"
                  >
                    Continue to Payments
                  </button>
                )}
              </div>
            )}

            {backendError && (
              <p role="alert" className="text-xs text-rose-600 dark:text-rose-300">
                {backendError}
              </p>
            )}

            <div className="flex flex-wrap items-center gap-3">
              <AnimatedButton
                variant="primary"
                leftIcon={<Play className="h-4 w-4" />}
                onClick={runScan}
                status={scanning ? 'loading' : 'idle'}
              >
                {scanning ? 'Inspecting…' : 'Run Inspection'}
              </AnimatedButton>
              <AnimatedButton
                variant="ghost"
                leftIcon={<RotateCcw className="h-4 w-4" />}
                onClick={() => {
                  setPrompt('');
                  setResult(null);
                  setQuotaError('');
                  setBackendError('');
                }}
              >
                Clear
              </AnimatedButton>
            </div>
          </div>

          {/* Trace Output Panel */}
          <div className="lg:col-span-6 fc-glass-strong rounded-3xl p-6 space-y-5 min-w-0">
            {result ? (
              <>
            <div className="flex items-center justify-between gap-4 border-b border-slate-300/60 dark:border-white/10 pb-4">
              <div className="flex items-center gap-3">
                {result.verdict === 'MALICIOUS' ? (
                  <ShieldAlert className="h-6 w-6 text-rose-600 dark:text-rose-400" />
                ) : result.verdict === 'SUSPICIOUS' ? (
                  <ShieldAlert className="h-6 w-6 text-amber-600 dark:text-amber-300" />
                ) : (
                  <ShieldCheck className="h-6 w-6 text-emerald-600 dark:text-emerald-400" />
                )}
                <div>
                  <p className="font-display text-lg font-bold text-slate-900 dark:text-white">
                    {result.verdict} · {result.category}
                  </p>
                  <p className="text-xs text-slate-500 dark:text-slate-400">
                    Action: {result.action} · Latency {result.latencyMs}ms
                  </p>
                </div>
              </div>
              <span className="font-mono text-xl font-bold tabular-nums text-blue-600 dark:text-sky-300">
                {result.riskScore}/100
              </span>
            </div>

            <div className="space-y-2.5">
              {result.layers.map((layer) => (
                <div
                  key={layer.id}
                  className="flex items-center justify-between gap-3 rounded-2xl bg-white/60 dark:bg-white/[0.04] border border-slate-200/70 dark:border-white/10 px-4 py-2.5 text-xs"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <CheckCircle2
                      className={`h-4 w-4 shrink-0 ${
                        layer.status === 'blocked'
                          ? 'text-rose-500'
                          : layer.status === 'flagged'
                            ? 'text-amber-500'
                            : 'text-emerald-500'
                      }`}
                    />
                    <span className="font-medium text-slate-900 dark:text-slate-100 truncate">
                      {layer.name}
                    </span>
                  </div>
                  <div className="flex items-center gap-3 font-mono shrink-0">
                    <span className="text-slate-500 dark:text-slate-400">{layer.durationMs}ms</span>
                    <span
                      className={`font-semibold uppercase ${
                        layer.status === 'blocked'
                          ? 'text-rose-600 dark:text-rose-300'
                          : layer.status === 'flagged'
                            ? 'text-amber-600 dark:text-amber-300'
                            : 'text-emerald-600 dark:text-emerald-300'
                      }`}
                    >
                      {layer.status}
                    </span>
                  </div>
                </div>
              ))}
            </div>
              </>
            ) : (
              <div className="min-h-48 flex items-center justify-center text-center text-sm text-slate-500 dark:text-slate-400">
                {scanning ? 'Waiting for the backend inspection…' : 'Run an inspection to see backend verdicts and layer results.'}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
