import { useOsStore } from './core/store';
import { TopChrome } from './shell/TopChrome';
import { CommandPalette } from './shell/CommandPalette';
import { KpiRibbon } from './shell/KpiRibbon';
import { FloatingHud } from './shell/FloatingHud';
import { StatusBar } from './shell/StatusBar';
import { NeuralIdeModule } from './modules/NeuralIdeModule';
import { ScenarioLabModule } from './modules/ScenarioLabModule';
import { ArsenalOracleModule } from './modules/ArsenalOracleModule';
import { TimeMachineModule } from './modules/TimeMachineModule';
import { ArtifactStudioModule } from './modules/ArtifactStudioModule';

export function App() {
  const ws = useOsStore((s) => s.activeWorkspace);

  return (
    <div className="min-h-screen flex flex-col bg-app text-primary">
      <TopChrome />
      <KpiRibbon />

      <main className="flex-1 p-3 pb-16 space-y-3">
        {ws === '00' && (
          <div className="space-y-3">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 os-split-grid">
              <NeuralIdeModule />
              <ScenarioLabModule />
            </div>
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-3 os-split-grid">
              <ArsenalOracleModule />
              <TimeMachineModule />
            </div>
            <ArtifactStudioModule />
          </div>
        )}
        {ws === '01' && <NeuralIdeModule />}
        {ws === '02' && <ScenarioLabModule />}
        {ws === '03' && <ArsenalOracleModule />}
        {ws === '04' && <TimeMachineModule />}
        {ws === '05' && <ArtifactStudioModule />}
      </main>

      <FloatingHud />
      <CommandPalette />
      <StatusBar />
    </div>
  );
}
export default App;
