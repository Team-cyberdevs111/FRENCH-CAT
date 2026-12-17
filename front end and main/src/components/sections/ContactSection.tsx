import React, { useState } from 'react';
import { motion } from 'motion/react';
import { Mail, MessageSquare, Shield } from 'lucide-react';
import FoldSend from '../reactbits/FoldSend';
import { useTheme } from '../brand/ThemeContext';
import { submitContact } from '../../lib/backendApi';

export const ContactSection: React.FC<{ onLoginRequired?: () => void }> = ({ onLoginRequired }) => {
  const { isDark } = useTheme();
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [topic, setTopic] = useState('Enterprise API Limits');
  const [message, setMessage] = useState('');
  const [errorMsg, setErrorMsg] = useState('');
  const [sentNotice, setSentNotice] = useState('');

  const handleFoldSend = async () => {
    setErrorMsg('');
    setSentNotice('');
    if (!name.trim() || !email.trim() || !message.trim()) {
      setErrorMsg('Please fill out your name, email, and message before sending.');
      throw new Error('Missing fields');
    }
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      setErrorMsg('Please enter a valid email address.');
      throw new Error('Invalid email');
    }
    try {
      await submitContact({
        name: name.trim(),
        email: email.trim(),
        topic,
        message: message.trim(),
      });
      setSentNotice('Message received. Our security team will follow up.');
      setMessage('');
    } catch (error) {
      const detail = error instanceof Error ? error.message : 'Message could not be sent.';
      setErrorMsg(detail);
      throw error;
    }
  };

  return (
    <section id="contact" className="py-20 sm:py-24 px-4 sm:px-6 overflow-x-clip">
      <div className="mx-auto max-w-6xl fc-glass-strong rounded-3xl p-6 sm:p-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true, amount: 0.2 }}
          className="lg:col-span-5 space-y-5"
        >
          <p className="text-xs font-semibold uppercase tracking-[0.2em] text-blue-600 dark:text-indigo-300">
            Contact & Custom Deployment
          </p>
          <h2 className="font-display text-3xl font-bold tracking-tight text-slate-900 dark:text-white">
            Talk with FRENCH CAT engineers
          </h2>
          <p className="text-sm leading-relaxed text-slate-600 dark:text-slate-300">
            Questions about unlimited API rate lanes, self-hosted policy runners, or custom red-team benchmarks? Send us a direct message.
          </p>

          <div className="space-y-3 pt-2 text-xs text-slate-700 dark:text-slate-300">
            <div className="flex items-center gap-3">
              <div className="h-8 w-8 rounded-xl bg-blue-500/12 dark:bg-sky-400/15 flex items-center justify-center shrink-0">
                <Mail className="h-4 w-4 text-blue-600 dark:text-sky-300" />
              </div>
              <span>security@frenchcat.dev</span>
            </div>
            <div className="flex items-center gap-3">
              <div className="h-8 w-8 rounded-xl bg-teal-500/12 dark:bg-teal-400/15 flex items-center justify-center shrink-0">
                <Shield className="h-4 w-4 text-teal-600 dark:text-teal-300" />
              </div>
              <span>Priority SLA included with FRENCH CAT Plus</span>
            </div>
            <div className="flex items-center gap-3">
              <div className="h-8 w-8 rounded-xl bg-indigo-500/12 dark:bg-indigo-400/15 flex items-center justify-center shrink-0">
                <MessageSquare className="h-4 w-4 text-indigo-600 dark:text-indigo-300" />
              </div>
              <span>Creator: Souhardya · Local-first verification</span>
            </div>
          </div>
        </motion.div>

        <form
          onSubmit={(e) => e.preventDefault()}
          className="lg:col-span-7 space-y-4 min-w-0"
        >
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label htmlFor="contact-name" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1.5">
                Your Name
              </label>
              <input
                id="contact-name"
                type="text"
                value={name}
                onChange={(e) => setName(e.target.value)}
                placeholder="Alex Rivera"
                className="w-full rounded-xl border border-slate-300/75 dark:border-white/15 bg-white/80 dark:bg-slate-950/60 px-3.5 py-2.5 text-sm text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500/50"
              />
            </div>

            <div>
              <label htmlFor="contact-email" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1.5">
                Work Email
              </label>
              <input
                id="contact-email"
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="alex@company.com"
                className="w-full rounded-xl border border-slate-300/75 dark:border-white/15 bg-white/80 dark:bg-slate-950/60 px-3.5 py-2.5 text-sm text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500/50"
              />
            </div>
          </div>

          <div>
            <label htmlFor="contact-topic" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1.5">
              Topic
            </label>
            <select
              id="contact-topic"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              className="w-full rounded-xl border border-slate-300/75 dark:border-white/15 bg-white/80 dark:bg-slate-950/60 px-3.5 py-2.5 text-sm text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500/50"
            >
              <option value="Enterprise API Limits">Enterprise API Limits & Plus Plan</option>
              <option value="Custom Policy Rules">Custom Firewall Policy Rules</option>
              <option value="Vulnerability Report">Security & Vulnerability Report</option>
              <option value="General Inquiry">General Inquiry</option>
            </select>
          </div>

          <div>
            <label htmlFor="contact-message" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1.5">
              Message
            </label>
            <textarea
              id="contact-message"
              rows={4}
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              placeholder="Tell us about your LLM architecture, expected volume, or integration questions..."
              className="w-full rounded-xl border border-slate-300/75 dark:border-white/15 bg-white/80 dark:bg-slate-950/60 p-3.5 text-sm text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-blue-500/50 resize-none"
            />
          </div>

          {errorMsg && (
            <p className="text-xs font-medium text-rose-600 dark:text-rose-300">{errorMsg}</p>
          )}
          {sentNotice && (
            <p className="text-xs font-medium text-emerald-600 dark:text-emerald-300">{sentNotice}</p>
          )}

          <div
            className="pt-1 flex items-center justify-end"
            onClickCapture={(event) => {
              if (onLoginRequired && (event.target as HTMLElement).closest('button')) {
                event.stopPropagation();
                onLoginRequired();
              }
            }}
          >
            <FoldSend
              onSend={handleFoldSend}
              label="Send message"
              pendingLabel="Sending"
              successLabel="Sent"
              retryLabel="Fix & retry"
              background={isDark ? '#818cf8' : '#2563eb'}
              color={isDark ? '#090a14' : '#ffffff'}
              successColor="#10b981"
              errorColor="#f43f5e"
              width={182}
              height={48}
              radius={14}
            />
          </div>
        </form>
      </div>
    </section>
  );
};
