# tests/test_system.py

from core.system.agent_orchestrator import AgentOrchestrator
import unittest
import sys
import asyncio
from unittest.mock import patch, AsyncMock, MagicMock


class TestAgentOrchestrator(unittest.TestCase):
    def setUp(self):
        """Setup method to create an instance of AgentOrchestrator."""
        self.modules_patcher = patch.dict(
            sys.modules,
            {
                'core.agents.market_sentiment_agent': MagicMock(),
                'core.agents.macroeconomic_analysis_agent': MagicMock(),
            },
        )
        self.modules_patcher.start()

        # Patch heavy dependencies within the orchestrator class usage
        self.llm_patcher = patch('core.system.agent_orchestrator.LLMPlugin')
        self.mock_llm = self.llm_patcher.start()

        self.broker_patcher = patch('core.system.agent_orchestrator.MessageBroker')
        self.mock_broker_cls = self.broker_patcher.start()
        self.mock_broker = self.mock_broker_cls.get_instance.return_value

        self.kernel_patcher = patch('core.system.agent_orchestrator.Kernel')
        self.mock_kernel = self.kernel_patcher.start()

        # Patch AGENT_CLASSES to avoid loading real agents during init or load_agents
        self.agent_classes_patcher = patch.dict('core.system.agent_orchestrator.AGENT_CLASSES', {}, clear=True)
        self.agent_classes_patcher.start()

        self.orchestrator = AgentOrchestrator()

    def tearDown(self):
        self.llm_patcher.stop()
        self.broker_patcher.stop()
        self.kernel_patcher.stop()
        self.agent_classes_patcher.stop()
        self.modules_patcher.stop()

    def test_execute_workflow(self):
        """Test executing different workflows."""
        # Test the "generate_newsletter" workflow
        self.orchestrator.workflows = {
            "generate_newsletter": {
                "agents": ["MarketSentimentAgent", "MacroeconomicAnalysisAgent"],
                "dependencies": {}
            }
        }

        mock_sentiment_agent = AsyncMock()
        mock_sentiment_agent.execute = AsyncMock(return_value="positive")
        mock_macro_agent = AsyncMock()
        mock_macro_agent.execute = AsyncMock(return_value={'GDP_growth': 2.5, 'inflation': 2.0})

        self.orchestrator.agents = {
            "MarketSentimentAgent": mock_sentiment_agent,
            "MacroeconomicAnalysisAgent": mock_macro_agent
        }

        result = asyncio.run(self.orchestrator.execute_workflow("generate_newsletter", initial_context={}))

        self.assertIsNotNone(result)
        self.assertIn("MarketSentimentAgent", result)
        self.assertIn("MacroeconomicAnalysisAgent", result)

    def test_agent_interactions(self):
        """Test interactions and data flow between agents."""
        mock_fund = AsyncMock()
        mock_tech = AsyncMock()
        mock_risk = AsyncMock()

        mock_fund.execute = AsyncMock(return_value={'some_data': 'some_value'})
        mock_tech.execute = AsyncMock(return_value={'other_data': 'other_value'})
        mock_risk.execute = AsyncMock(return_value={'risk_score': 0.5})

        self.orchestrator.agents = {
            "FundamentalAnalystAgent": mock_fund,
            "TechnicalAnalystAgent": mock_tech,
            "RiskAssessmentAgent": mock_risk
        }

        self.orchestrator.workflows = {
            "perform_company_analysis": {
                "agents": ["FundamentalAnalystAgent", "TechnicalAnalystAgent", "RiskAssessmentAgent"],
                "dependencies": {
                    "RiskAssessmentAgent": ["FundamentalAnalystAgent", "TechnicalAnalystAgent"]
                }
            }
        }

        asyncio.run(self.orchestrator.execute_workflow("perform_company_analysis",
                    initial_context={'company_data': {'name': 'Example Corp'}}))

        mock_risk.execute.assert_called_once()
        call_kwargs = mock_risk.execute.call_args.kwargs
        self.assertIn('FundamentalAnalystAgent', call_kwargs)
        self.assertEqual(call_kwargs['FundamentalAnalystAgent'], {'some_data': 'some_value'})


if __name__ == '__main__':
    unittest.main()
