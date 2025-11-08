"""Evaluation framework for RAG pipeline.

This module provides metrics and evaluation utilities for comparing
different RAG configurations.
"""

import time
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from rich.console import Console
from rich.table import Table
import yaml

console = Console()


class RAGEvaluator:
    """Evaluator for RAG pipeline performance.

    This class provides metrics and utilities for evaluating
    different RAG configurations.
    """

    def __init__(self, output_dir: Path):
        """Initialize evaluator.

        Args:
            output_dir: Directory for evaluation results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_test_questions(self, questions_file: Path) -> List[Dict[str, Any]]:
        """Load test questions from YAML file.

        Args:
            questions_file: Path to questions YAML file

        Returns:
            List of question dictionaries

        Expected format:
        ```yaml
        questions:
          - question: "KVKK nedir?"
            expected_keywords: ["kişisel veri", "koruma", "kanun"]
            category: "definition"
          - question: "..."
        ```
        """
        if not questions_file.exists():
            console.print(f"[yellow]Warning: Questions file {questions_file} not found[/yellow]")
            console.print("[yellow]Creating example questions file...[/yellow]")
            self._create_example_questions(questions_file)

        with open(questions_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        return data.get('questions', [])

    def _create_example_questions(self, questions_file: Path) -> None:
        """Create example questions file.

        Args:
            questions_file: Path to save questions
        """
        example_questions = {
            'questions': [
                {
                    'question': 'KVKK nedir?',
                    'expected_keywords': ['kişisel veri', 'koruma', 'kanun'],
                    'category': 'definition',
                },
                {
                    'question': 'KVKK kapsamında kişisel veri ne demektir?',
                    'expected_keywords': ['kimliği belirli', 'belirlenebilir', 'gerçek kişi'],
                    'category': 'definition',
                },
                {
                    'question': 'Veri sorumlusunun yükümlülükleri nelerdir?',
                    'expected_keywords': ['aydınlatma', 'güvenlik', 'saklama'],
                    'category': 'obligations',
                },
            ]
        }

        questions_file.parent.mkdir(parents=True, exist_ok=True)
        with open(questions_file, 'w', encoding='utf-8') as f:
            yaml.dump(example_questions, f, allow_unicode=True, default_flow_style=False)

        console.print(f"[green]  ✓ Created example questions at {questions_file}[/green]")

    def evaluate_retrieval(
        self,
        retrieval_manager,
        test_questions: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Evaluate retrieval quality.

        Args:
            retrieval_manager: Retrieval manager instance
            test_questions: List of test question dictionaries

        Returns:
            Dictionary with retrieval metrics
        """
        console.print("\n[bold]Evaluating retrieval quality...[/bold]\n")

        retrieval_times = []
        keyword_matches = []
        num_docs_retrieved = []

        for q_data in test_questions:
            query = q_data['question']
            expected_keywords = q_data.get('expected_keywords', [])

            # Measure retrieval time
            start_time = time.time()
            docs = retrieval_manager.retrieve(query)
            retrieval_time = time.time() - start_time

            retrieval_times.append(retrieval_time)
            num_docs_retrieved.append(len(docs))

            # Check keyword presence in retrieved docs
            if expected_keywords:
                all_content = " ".join([doc.page_content.lower() for doc in docs])
                matches = sum(1 for kw in expected_keywords if kw.lower() in all_content)
                keyword_matches.append(matches / len(expected_keywords))

        metrics = {
            'avg_retrieval_time_ms': np.mean(retrieval_times) * 1000,
            'std_retrieval_time_ms': np.std(retrieval_times) * 1000,
            'avg_docs_retrieved': np.mean(num_docs_retrieved),
            'avg_keyword_match_rate': np.mean(keyword_matches) if keyword_matches else 0,
            'num_questions': len(test_questions),
        }

        self._print_metrics_table("Retrieval Metrics", metrics)

        return metrics

    def evaluate_generation(
        self,
        llm_manager,
        retrieval_manager,
        test_questions: List[Dict[str, Any]],
        baseline: bool = False,
        full_document: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate generation quality.

        Args:
            llm_manager: LLM manager instance
            retrieval_manager: Retrieval manager instance (for RAG)
            test_questions: List of test question dictionaries
            baseline: Whether this is baseline (non-RAG) evaluation
            full_document: Full document text (for baseline)

        Returns:
            Dictionary with generation metrics
        """
        mode = "Baseline (Non-RAG)" if baseline else "RAG"
        console.print(f"\n[bold]Evaluating generation quality ({mode})...[/bold]\n")

        generation_times = []
        answer_lengths = []
        keyword_matches = []
        answers = []

        for q_data in test_questions:
            query = q_data['question']
            expected_keywords = q_data.get('expected_keywords', [])

            start_time = time.time()

            if baseline and full_document:
                answer = llm_manager.generate_baseline(query, full_document)
            else:
                # RAG: retrieve then generate
                context = retrieval_manager.get_context_string(query)
                answer = llm_manager.generate_with_context(query, context)

            generation_time = time.time() - start_time

            generation_times.append(generation_time)
            answer_lengths.append(len(answer))
            answers.append({'question': query, 'answer': answer})

            # Check keyword presence in answer
            if expected_keywords:
                matches = sum(1 for kw in expected_keywords if kw.lower() in answer.lower())
                keyword_matches.append(matches / len(expected_keywords))

        metrics = {
            'mode': mode,
            'avg_generation_time_s': np.mean(generation_times),
            'std_generation_time_s': np.std(generation_times),
            'avg_answer_length': np.mean(answer_lengths),
            'avg_keyword_match_rate': np.mean(keyword_matches) if keyword_matches else 0,
            'num_questions': len(test_questions),
            'answers': answers,
        }

        self._print_metrics_table(f"Generation Metrics ({mode})", metrics)

        return metrics

    def evaluate_end_to_end(
        self,
        llm_manager,
        retrieval_manager,
        test_questions: List[Dict[str, Any]],
        config_name: str,
    ) -> Dict[str, Any]:
        """Run complete end-to-end evaluation.

        Args:
            llm_manager: LLM manager instance
            retrieval_manager: Retrieval manager instance
            test_questions: List of test question dictionaries
            config_name: Name of configuration being tested

        Returns:
            Dictionary with all evaluation results
        """
        console.print(f"\n[bold cyan]Starting end-to-end evaluation: {config_name}[/bold cyan]\n")

        # Retrieval evaluation
        retrieval_metrics = self.evaluate_retrieval(retrieval_manager, test_questions)

        # Generation evaluation
        generation_metrics = self.evaluate_generation(
            llm_manager, retrieval_manager, test_questions
        )

        # Combine results
        results = {
            'config_name': config_name,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'retrieval_metrics': retrieval_metrics,
            'generation_metrics': generation_metrics,
        }

        # Save results
        self.save_results(results, config_name)

        console.print(f"\n[bold green]✓ Evaluation complete for {config_name}[/bold green]\n")

        return results

    def compare_configurations(
        self,
        results_list: List[Dict[str, Any]],
    ) -> None:
        """Compare results from multiple configurations.

        Args:
            results_list: List of evaluation result dictionaries
        """
        if not results_list:
            console.print("[yellow]No results to compare[/yellow]")
            return

        console.print("\n[bold]Configuration Comparison:[/bold]\n")

        # Create comparison table
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Config")
        table.add_column("Retrieval Time (ms)")
        table.add_column("Generation Time (s)")
        table.add_column("Keyword Match")
        table.add_column("Docs Retrieved")

        for result in results_list:
            config = result['config_name']
            retr = result['retrieval_metrics']
            gen = result['generation_metrics']

            table.add_row(
                config,
                f"{retr['avg_retrieval_time_ms']:.1f}",
                f"{gen['avg_generation_time_s']:.2f}",
                f"{gen['avg_keyword_match_rate']:.2%}",
                f"{retr['avg_docs_retrieved']:.1f}",
            )

        console.print(table)

    def save_results(
        self,
        results: Dict[str, Any],
        config_name: str,
    ) -> None:
        """Save evaluation results to file.

        Args:
            results: Results dictionary
            config_name: Configuration name
        """
        filename = f"{config_name}_{int(time.time())}.json"
        filepath = self.output_dir / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        console.print(f"[green]  ✓ Results saved to {filepath}[/green]")

    def _print_metrics_table(
        self,
        title: str,
        metrics: Dict[str, Any],
    ) -> None:
        """Print metrics in a nice table format.

        Args:
            title: Table title
            metrics: Metrics dictionary
        """
        table = Table(show_header=True, header_style="bold magenta", title=title)
        table.add_column("Metric")
        table.add_column("Value")

        for key, value in metrics.items():
            if key == 'answers':  # Skip printing full answers in table
                continue

            if isinstance(value, float):
                if 'rate' in key or 'ratio' in key:
                    value_str = f"{value:.2%}"
                elif value < 1:
                    value_str = f"{value:.4f}"
                else:
                    value_str = f"{value:.2f}"
            else:
                value_str = str(value)

            table.add_row(key, value_str)

        console.print(table)
        console.print()


if __name__ == "__main__":
    # Example usage
    evaluator = RAGEvaluator(output_dir=Path("experiments/results"))

    # Load test questions
    questions = evaluator.load_test_questions(Path("evaluation/questions.yaml"))

    console.print(f"\n[bold]Loaded {len(questions)} test questions[/bold]\n")

    for q in questions:
        console.print(f"  - {q['question']}")
