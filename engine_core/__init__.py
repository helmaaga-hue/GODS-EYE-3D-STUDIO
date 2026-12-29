"""GOD'S EYE shared engine architecture and integration layer."""
from .engine_contracts import Engine, EngineInfo, EngineResult, EngineState, ProjectContext
from .engine_manager import EngineManager
from .event_bus import EventBus, EngineEvent
from .shared_project import SharedProjectState
from .integration import EngineCoordinator, DEPENDENCY_GRAPH

__all__ = [
    "Engine", "EngineInfo", "EngineResult", "EngineState", "ProjectContext",
    "EngineManager", "EventBus", "EngineEvent", "SharedProjectState",
    "EngineCoordinator", "DEPENDENCY_GRAPH",
]
