import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { ThemeProvider, useTheme } from './components/brand/ThemeContext';
import { CookieBanner } from './components/brand/CookieBanner';
import { BlackCursor } from './components/brand/BlackCursor';
import PatternWaves from './components/reactbits/PatternWaves';
import { AnimatedHeader } from './components/navigation/AnimatedHeader';
import { AnimatedFooter } from './components/navigation/AnimatedFooter';
import { HeroSection } from './components/sections/HeroSection';
import { TrustStripSection } from './components/sections/TrustStripSection';
import { FeaturesSection } from './components/sections/FeaturesSection';
import { HowItWorksSection } from './components/sections/HowItWorksSection';
import { ThreatsSection } from './components/sections/ThreatsSection';
import { PlaygroundSection } from './components/sections/PlaygroundSection';
import { DeveloperIntegrationSection } from './components/sections/DeveloperIntegrationSection';
import { PricingSection } from './components/sections/PricingSection';
import { ContactSection } from './components/sections/ContactSection';
import { FaqSection } from './components/sections/FaqSection';
import { AuthPage } from './components/auth/AuthPages';
import { PaymentsPage } from './components/payments/PaymentsPage';
import { DashboardShell } from './components/dashboard/DashboardShell';
import { OverviewView } from './components/dashboard/OverviewView';
import { ProjectsView, PoliciesView } from './components/dashboard/ProjectsAndPoliciesViews';
import { LiveScannerView, AttackSimulatorView } from './components/dashboard/ScannerAndSimulatorViews';
import {
  ThreatIntelView,
  LogsAuditView,
  AnalyticsView,
  DocumentationView,
} from './components/dashboard/IntelligenceLogsAnalyticsViews';
import { ApiKeysView, SettingsView } from './components/dashboard/ApiKeysAndSettingsViews';
import {
  createApiKey,
  createProject as createProjectApi,
  getApiKeys,
  getAnalytics,
  getCurrentUserApi,
  getLogs,
  getPolicies,
  getProjects,
  getUsage,
  logout as logoutApi,
  resetWorkspace,
  revokeApiKey,
  rotateApiKey,
  savePolicy as savePolicyApi,
  updateProfile,
  updateProject,
} from './lib/backendApi';
import type {
  ApiKeyRecord,
  AuthUser,
  CreditUsageState,
  DashboardTab,
  PolicyConfig,
  ProjectItem,
  RoutePath,
  ScanResult,
  TelemetryLogEntry,
} from './lib/types';
import type { AnalyticsSummary } from './lib/backendApi';

const Assistant = lazy(() =>
  import('./components/assistant/Assistant').then(({ Assistant: AssistantPage }) => ({
    default: AssistantPage,
  }))
);
const NewsPage = lazy(() =>
  import('./components/news/NewsPage').then(({ NewsPage: CyberNewsPage }) => ({
    default: CyberNewsPage,
  }))
);

function resolvePath(): RoutePath {
  const path = window.location.pathname;
  if (path === '/news') return '/news';
  if (path === '/assistant') return '/assistant';
  if (path === '/login') return '/login';
  if (path === '/register') return '/register';
  if (path === '/dashboard') return '/dashboard';
  if (path === '/payments.php') {
    window.history.replaceState({}, '', '/payments');
    return '/payments';
  }
  if (path === '/payments') return '/payments';
  if (path === '/docs') return '/docs';
  return '/';
}

function requiresLogin(route: RoutePath) {
  return ['/dashboard', '/news', '/payments'].includes(route);
}

function AppContent() {
  const loginDialog = useRef<HTMLDialogElement>(null);
  const requestLogin = () => loginDialog.current?.showModal();
  const [sessionExpired, setSessionExpired] = useState(false);
  useEffect(() => {
    const expire = () => {
      setUser(null);
      setSessionExpired(true);
    };
    window.addEventListener('session-expired', expire);
    return () => window.removeEventListener('session-expired', expire);
  }, []);
  const { isDark } = useTheme();
  const [route, setRoute] = useState<RoutePath>(() => resolvePath());
  const [activeSection, setActiveSection] = useState<string>('home');
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authLoading, setAuthLoading] = useState(true);
  const [workspaceError, setWorkspaceError] = useState('');

  const [dashboardTab, setDashboardTab] = useState<DashboardTab>('overview');
  const [projects, setProjects] = useState<ProjectItem[]>([]);
  const [selectedProjectId, setSelectedProjectId] = useState('');
  const [environment, setEnvironment] = useState<'production' | 'staging' | 'development'>('production');
  const [policies, setPolicies] = useState<PolicyConfig[]>([]);
  const [apiKeys, setApiKeys] = useState<ApiKeyRecord[]>([]);
  const [logs, setLogs] = useState<TelemetryLogEntry[]>([]);
  const [analytics, setAnalytics] = useState<AnalyticsSummary>({
    total: 0,
    safe: 0,
    suspicious: 0,
    blocked: 0,
    average_latency_ms: 0,
    categories: {},
  });
  const [usage, setUsage] = useState<CreditUsageState>({
    plan: 'free',
    usedToday: 0,
    dailyLimit: 1_000_000,
    resetDate: new Date().toISOString().slice(0, 10),
  });

  const loadWorkspaceData = async () => {
    const [nextProjects, nextPolicies, nextLogs, nextUsage, nextAnalytics] = await Promise.all([
      getProjects(),
      getPolicies(),
      getLogs(),
      getUsage(),
      getAnalytics(),
    ]);
    const nextKeys = await getApiKeys(nextProjects);
    const selectedProject =
      nextProjects.find((project) => project.id === selectedProjectId) ?? nextProjects[0];
    setProjects(nextProjects);
    setSelectedProjectId(selectedProject?.id ?? '');
    if (selectedProject) setEnvironment(selectedProject.environment);
    setPolicies(nextPolicies);
    setApiKeys(nextKeys);
    setLogs(nextLogs);
    setAnalytics(nextAnalytics);
    setUsage({
      plan: nextUsage.plan,
      usedToday: nextUsage.used_tokens,
      dailyLimit: nextUsage.daily_limit ?? Number.MAX_SAFE_INTEGER,
      resetDate: new Date().toISOString().slice(0, 10),
    });
  };

  useEffect(() => {
    let active = true;
    getCurrentUserApi()
      .then(async (currentUser) => {
        if (!active) return;
        setUser(currentUser);
        if (currentUser) {
          try {
            await loadWorkspaceData();
          } catch (error) {
            if (active) setWorkspaceError(error instanceof Error ? error.message : 'Workspace data could not be loaded.');
          }
        }
      })
      .catch((error) => {
        if (active) setWorkspaceError(error instanceof Error ? error.message : 'Authentication service is unavailable.');
      })
      .finally(() => {
        if (active) setAuthLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (authLoading || user || (!requiresLogin(route) && !sessionExpired)) return;
    if (requiresLogin(route)) {
      window.history.replaceState({}, '', '/');
      setRoute('/');
    }
    setSessionExpired(false);
    requestLogin();
  }, [authLoading, route, user, sessionExpired]);

  useEffect(() => {
    const onPopState = () => setRoute(resolvePath());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  useEffect(() => {
    if (route !== '/') return;
    const ids = ['top', 'features', 'how-it-works', 'playground', 'pricing', 'contact', 'faq'];
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            const id = entry.target.id;
            setActiveSection(id === 'top' ? 'home' : id);
          }
        }
      },
      { rootMargin: '-30% 0px -55% 0px', threshold: 0.05 }
    );
    ids.forEach((id) => {
      const el = document.getElementById(id);
      if (el) observer.observe(el);
    });
    return () => observer.disconnect();
  }, [route]);

  const navigate = (nextRoute: RoutePath, hash?: string) => {
    if (!user && requiresLogin(nextRoute)) {
      requestLogin();
      return;
    }

    const finalRoute = nextRoute === '/docs' ? '/' : nextRoute;
    const targetHash = nextRoute === '/docs' ? '#developers' : hash;

    if (window.location.pathname !== finalRoute) {
      window.history.pushState({}, '', finalRoute);
      setRoute(finalRoute);
    }

    if (targetHash) {
      window.setTimeout(() => {
        const el = document.getElementById(targetHash.replace('#', ''));
        if (el) {
          el.scrollIntoView({ behavior: 'smooth', block: 'start' });
        } else {
          window.scrollTo({ top: 0, behavior: 'smooth' });
        }
      }, 90);
    } else {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  const handleAuthSuccess = async (authedUser: AuthUser) => {
    setUser(authedUser);
    setWorkspaceError('');
    try {
      await loadWorkspaceData();
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Workspace data could not be loaded.');
    }
    window.history.pushState({}, '', '/dashboard');
    setRoute('/dashboard');
  };

  const handleLogout = async () => {
    try {
      await logoutApi();
      setUser(null);
      setProjects([]);
      setSelectedProjectId('');
      setEnvironment('production');
      setPolicies([]);
      setApiKeys([]);
      setLogs([]);
      setAnalytics({
        total: 0,
        safe: 0,
        suspicious: 0,
        blocked: 0,
        average_latency_ms: 0,
        categories: {},
      });
      setUsage({
        plan: 'free',
        usedToday: 0,
        dailyLimit: 1_000_000,
        resetDate: new Date().toISOString().slice(0, 10),
      });
      window.history.pushState({}, '', '/');
      setRoute('/');
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Sign out failed.');
    }
  };

  const handleRecordScan = async (_scan: ScanResult, _source: 'scanner' | 'simulator') => {
    try {
      const [nextLogs, nextUsage, nextAnalytics] = await Promise.all([getLogs(), getUsage(), getAnalytics()]);
      setLogs(nextLogs);
      setAnalytics(nextAnalytics);
      setUsage({
        plan: nextUsage.plan,
        usedToday: nextUsage.used_tokens,
        dailyLimit: nextUsage.daily_limit ?? Number.MAX_SAFE_INTEGER,
        resetDate: new Date().toISOString().slice(0, 10),
      });
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Scan history could not be refreshed.');
    }
  };

  const handleCreateProject = async (proj: ProjectItem) => {
    try {
      const created = await createProjectApi(proj);
      setProjects((current) => [created, ...current]);
      setSelectedProjectId(created.id);
      setEnvironment(created.environment);
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Project could not be created.');
    }
  };

  const handleToggleProjectStatus = async (id: string) => {
    const project = projects.find((item) => item.id === id);
    if (!project) return;
    const updated = {
      ...project,
      status: (project.status === 'active' ? 'paused' : 'active') as ProjectItem['status'],
    };
    try {
      const saved = await updateProject(updated);
      setProjects((current) => current.map((p) => p.id === id ? saved : p));
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Project status could not be updated.');
    }
  };

  const handleSavePolicy = async (policy: PolicyConfig) => {
    const exists = policies.some((p) => p.id === policy.id);
    try {
      const saved = await savePolicyApi({ ...policy, id: exists ? policy.id : '' });
      setPolicies((current) => exists
        ? current.map((p) => (p.id === saved.id ? saved : p))
        : [saved, ...current]);
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Policy could not be saved.');
    }
  };

  const handleCreateDefaultPolicy = () => {
    if (!selectedProjectId) {
      setWorkspaceError('Create a project before configuring a policy.');
      return;
    }
    const newPol: PolicyConfig = {
      id: '',
      name: 'Default Workspace Policy',
      projectId: selectedProjectId,
      blockThreshold: 65,
      reviewThreshold: 32,
      enableNormalizer: true,
      enableRuleEngine: true,
      enableSimilarity: true,
      enableClassifier: true,
      enableLlmJudge: true,
      enableOutputGuard: true,
      toolGuardMode: 'strict',
      updatedAt: new Date().toISOString(),
      version: 1,
    };
    void handleSavePolicy(newPol);
  };

  const handleCreateApiKey = async (input: {
    name: string;
    projectId: string;
    environment: ApiKeyRecord['environment'];
    permissions: ApiKeyRecord['permissions'];
    expiryDays: number;
  }) => {
    const created = await createApiKey(input);
    const projectName = projects.find((project) => project.id === input.projectId)?.name ?? 'Project';
    const record = { ...created.record, projectName };
    setApiKeys((current) => [record, ...current]);
    return { record, secret: created.secret };
  };

  const handleRotateApiKey = async (id: string) => {
    const result = await rotateApiKey(id);
    setApiKeys((current) => current.map((key) =>
      key.id === id ? { ...key, maskedKey: result.maskedKey, lastUsedAt: null } : key
    ));
    return result.secret;
  };

  const handleRevokeApiKey = async (id: string) => {
    await revokeApiKey(id);
    setApiKeys((current) => current.map((key) => key.id === id ? { ...key, status: 'revoked' } : key));
  };

  const handleUpdateProfile = async (
    updates: Partial<Pick<AuthUser, 'name' | 'organization' | 'role' | 'avatarNote'>>
  ) => {
    if (!user) return;
    try {
      const updated = await updateProfile({ ...user, ...updates });
      setUser(updated);
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Profile could not be updated.');
      throw error;
    }
  };

  const handleResetWorkspace = async () => {
    try {
      await resetWorkspace();
      setProjects([]);
      setPolicies([]);
      setApiKeys([]);
      setLogs([]);
      setAnalytics({
        total: 0,
        safe: 0,
        suspicious: 0,
        blocked: 0,
        average_latency_ms: 0,
        categories: {},
      });
      setSelectedProjectId('');
      setEnvironment('production');
    } catch (error) {
      setWorkspaceError(error instanceof Error ? error.message : 'Workspace data could not be reset.');
      throw error;
    }
  };

  if (requiresLogin(route) && authLoading) {
    return <div className="min-h-screen flex items-center justify-center text-sm text-slate-600 dark:text-slate-300">Restoring secure session…</div>;
  }

  if (route === '/dashboard' && user) {
    return (
      <>
        <DashboardShell
          user={user}
          activeTab={dashboardTab}
          onSelectTab={setDashboardTab}
          projects={projects}
          selectedProjectId={selectedProjectId}
          onSelectProject={(id) => {
            setSelectedProjectId(id);
            const selected = projects.find((project) => project.id === id);
            if (selected) setEnvironment(selected.environment);
          }}
          environment={environment}
          onSelectEnvironment={(nextEnvironment) => {
            setEnvironment(nextEnvironment);
            const selected = projects.find((project) => project.id === selectedProjectId);
            if (selected) {
              void updateProject({ ...selected, environment: nextEnvironment })
                .then((saved) => setProjects((current) => current.map((p) => p.id === saved.id ? saved : p)))
                .catch((error) => setWorkspaceError(error instanceof Error ? error.message : 'Environment could not be updated.'));
            }
          }}
          logs={logs}
          onNavigate={(r) => navigate(r)}
          onLogout={handleLogout}
        >
          {workspaceError && (
            <p role="alert" className="mb-4 rounded-xl border border-rose-500/35 bg-rose-500/10 px-4 py-3 text-xs text-rose-700 dark:text-rose-200">
              {workspaceError}
            </p>
          )}
          <AnimatePresence mode="wait">
            <motion.div
              key={dashboardTab}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
            >
              {dashboardTab === 'overview' && (
                <OverviewView
                  logs={logs}
                  projects={projects}
                  policies={policies}
                  analytics={analytics}
                  onNavigateTab={setDashboardTab}
                />
              )}
              {dashboardTab === 'projects' && (
                <ProjectsView
                  projects={projects}
                  onCreateProject={handleCreateProject}
                  onToggleStatus={handleToggleProjectStatus}
                />
              )}
              {dashboardTab === 'scanner' && (
                <LiveScannerView
                  onRecordScan={handleRecordScan}
                  projectId={selectedProjectId}
                  environment={environment}
                />
              )}
              {dashboardTab === 'simulator' && (
                <AttackSimulatorView
                  onRecordScan={handleRecordScan}
                  projectId={selectedProjectId}
                  environment={environment}
                />
              )}
              {dashboardTab === 'threats' && <ThreatIntelView counts={analytics.categories} />}
              {dashboardTab === 'policies' && (
                <PoliciesView
                  policies={policies}
                  onSavePolicy={handleSavePolicy}
                  onCreateDefaultPolicy={handleCreateDefaultPolicy}
                />
              )}
              {dashboardTab === 'logs' && <LogsAuditView logs={logs} />}
              {dashboardTab === 'analytics' && <AnalyticsView analytics={analytics} />}
              {dashboardTab === 'api-keys' && (
                <ApiKeysView
                  apiKeys={apiKeys.filter((key) => key.status !== 'revoked')}
                  projects={projects}
                  onCreateKey={handleCreateApiKey}
                  onRotateKey={handleRotateApiKey}
                  onRevokeKey={handleRevokeApiKey}
                />
              )}
              {dashboardTab === 'docs' && <DocumentationView />}
              {dashboardTab === 'settings' && (
                <SettingsView
                  user={user}
                  plan={usage.plan}
                  usage={usage}
                  onUpdateProfile={handleUpdateProfile}
                  onResetWorkspace={handleResetWorkspace}
                  onNavigate={(r, h) => navigate(r, h)}
                />
              )}
            </motion.div>
          </AnimatePresence>
        </DashboardShell>
        <CookieBanner />
      </>
    );
  }

  return (
    <div className="relative min-h-screen flex flex-col">
      <dialog
        ref={loginDialog}
        aria-labelledby="login-required-title"
        aria-describedby="login-required-description"
        className="m-auto w-[calc(100%-2rem)] max-w-sm rounded-3xl border border-slate-200 bg-white p-6 text-slate-900 shadow-2xl backdrop:bg-slate-950/60 backdrop:backdrop-blur-sm dark:border-white/10 dark:bg-[#101322] dark:text-white"
      >
        <h2 id="login-required-title" className="text-xl font-semibold">Sign in to continue</h2>
        <p id="login-required-description" className="mt-2 text-sm leading-6 text-slate-600 dark:text-slate-300">
          Log in or create a free account to send messages to the AI Assistant, run inspections, and access other FRENCH CAT features.
        </p>
        <div className="mt-6 flex justify-end gap-3">
          <button type="button" className="cursor-pointer rounded-xl px-4 py-2 text-sm" onClick={() => loginDialog.current?.close()}>
            Cancel
          </button>
          <button
            type="button"
            className="cursor-pointer rounded-xl bg-blue-600 px-5 py-2 text-sm font-semibold text-white hover:bg-blue-700"
            onClick={() => {
              loginDialog.current?.close();
              navigate('/login');
            }}
          >
            Log in
          </button>
        </div>
      </dialog>
      {/* React Bits PatternWaves Website Background */}
      {route !== '/assistant' && route !== '/news' && (
        <div className="pointer-events-none fixed inset-0 z-0 opacity-45 dark:opacity-55" aria-hidden="true">
          <PatternWaves
            preset="silk"
            color={isDark ? '#818cf8' : '#2563eb'}
            backgroundColor="transparent"
            opacity={isDark ? 0.52 : 0.4}
            fade="edges"
            speed={0.35}
            interactive
          />
        </div>
      )}

      <div className="relative z-10 flex flex-col min-h-screen">
        <AnimatedHeader
          currentRoute={route}
          activeSection={activeSection}
          user={user}
          onNavigate={navigate}
        />

        <div className="flex-1">
          {!user && requiresLogin(route) ? null : route === '/assistant' ? (
            <Suspense
              fallback={
                <div
                  role="status"
                  className="flex min-h-[60vh] items-center justify-center px-6 text-sm text-slate-600 dark:text-slate-300"
                >
                  Loading assistant...
                </div>
              }
            >
              <Assistant
                key={user?.id ?? 'guest'}
                onLoginRequired={requestLogin}
                onNavigate={navigate}
                user={user}
                projectId={selectedProjectId}
              />
            </Suspense>
          ) : route === '/news' ? (
            <Suspense
              fallback={
                <div
                  role="status"
                  className="flex min-h-[60vh] items-center justify-center bg-[#080b10] px-6 text-sm text-slate-300"
                >
                  Loading cyber intelligence…
                </div>
              }
            >
              <NewsPage />
            </Suspense>
          ) : route === '/payments' ? (
            <PaymentsPage onNavigate={navigate} />
          ) : route === '/login' || route === '/register' ? (
            <AuthPage
              mode={route === '/login' ? 'login' : 'register'}
              onAuthSuccess={handleAuthSuccess}
              onNavigate={(r) => navigate(r)}
            />
          ) : (
            <main>
              <HeroSection onLoginRequired={requestLogin} user={user} onNavigate={navigate} />
              <TrustStripSection />
              <FeaturesSection />
              <HowItWorksSection />
              <ThreatsSection />
              <PlaygroundSection onNavigate={navigate} onLoginRequired={user ? undefined : requestLogin} />
              <DeveloperIntegrationSection />
              <PricingSection onNavigate={navigate} user={user} />
              <ContactSection onLoginRequired={user ? undefined : requestLogin} />
              <FaqSection />
              <AnimatedFooter onNavigate={navigate} />
            </main>
          )}
        </div>
      </div>

      {workspaceError && (
        <p role="alert" className="fixed bottom-5 left-1/2 z-50 w-[min(90vw,36rem)] -translate-x-1/2 rounded-xl border border-rose-500/35 bg-white/95 px-4 py-3 text-xs text-rose-700 shadow-lg dark:bg-slate-950/95 dark:text-rose-200">
          {workspaceError}
        </p>
      )}
      <CookieBanner />
    </div>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <BlackCursor />
      <AppContent />
    </ThemeProvider>
  );
}
