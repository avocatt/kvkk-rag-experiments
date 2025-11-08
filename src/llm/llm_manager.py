"""LLM integration for RAG pipeline using Ollama.

This module provides integration with local LLMs via Ollama,
allowing experimentation with different models and quantizations.
"""

import time
from typing import Optional, List
from langchain_community.llms import Ollama
from rich.console import Console

from ..config import LLMConfig

console = Console()


class LLMManager:
    """Manager for LLM operations.

    This class handles local LLM integration via Ollama for the RAG pipeline.

    Attributes:
        config: LLM configuration
        llm: The Ollama LLM instance
    """

    def __init__(self, config: LLMConfig):
        """Initialize LLM manager.

        Args:
            config: LLM configuration
        """
        self.config = config

        # Create model name with quantization if specified
        model_name = config.model.value
        if config.quantization:
            # Ollama uses model:quantization format (e.g., llama3.1:8b-q8_0)
            base_model = model_name.split(':')[0]
            size = model_name.split(':')[1] if ':' in model_name else ""
            model_name = f"{base_model}:{size}-{config.quantization.value}" if size else f"{base_model}:{config.quantization.value}"

        console.print(f"\n[blue]Initializing Ollama LLM: {model_name}[/blue]")
        console.print(f"  Temperature: {config.temperature}")
        console.print(f"  Max tokens: {config.max_tokens}")

        try:
            self.llm = Ollama(
                model=model_name,
                temperature=config.temperature,
                num_predict=config.max_tokens,
                top_p=config.top_p,
            )
            console.print(f"[green]  ✓ LLM initialized successfully[/green]\n")

        except Exception as e:
            console.print(f"[red]  ✗ Error initializing LLM: {e}[/red]")
            console.print(f"[yellow]  Make sure Ollama is running and model '{model_name}' is available[/yellow]")
            console.print(f"[yellow]  Run: ollama pull {config.model.value}[/yellow]\n")
            raise

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Generate text from a prompt.

        Args:
            prompt: The input prompt
            system_prompt: Optional system prompt

        Returns:
            Generated text
        """
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        else:
            full_prompt = prompt

        console.print("[dim]Generating response...[/dim]")
        start_time = time.time()

        try:
            response = self.llm.invoke(full_prompt)
            elapsed = time.time() - start_time

            console.print(f"[dim]  Generated {len(response)} characters in {elapsed:.2f}s[/dim]\n")

            return response

        except Exception as e:
            console.print(f"[red]  ✗ Error generating response: {e}[/red]")
            raise

    def generate_with_context(
        self,
        query: str,
        context: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Generate answer using retrieved context (RAG).

        Args:
            query: User query
            context: Retrieved context documents
            system_prompt: Optional system prompt

        Returns:
            Generated answer
        """
        if system_prompt is None:
            system_prompt = """Sen KVKK (Kişisel Verilerin Korunması Kanunu) konusunda uzman bir asistansın.
Verilen bağlam bilgilerini kullanarak soruları Türkçe olarak net ve doğru bir şekilde yanıtla.
Eğer bağlamda cevap yoksa, bilmediğini söyle. Yanıtlarını bağlamdaki bilgilerle destekle."""

        prompt = f"""Bağlam:
{context}

Soru: {query}

Yanıt:"""

        return self.generate(prompt, system_prompt)

    def generate_baseline(
        self,
        query: str,
        full_document: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Generate answer using full document context (baseline, non-RAG).

        Args:
            query: User query
            full_document: Full document text
            system_prompt: Optional system prompt

        Returns:
            Generated answer
        """
        console.print("[yellow]Using baseline (full document context)[/yellow]")

        if system_prompt is None:
            system_prompt = """Sen KVKK (Kişisel Verilerin Korunması Kanunu) konusunda uzman bir asistansın.
Verilen dokümanı kullanarak soruları Türkçe olarak net ve doğru bir şekilde yanıtla."""

        prompt = f"""Doküman:
{full_document}

Soru: {query}

Yanıt:"""

        return self.generate(prompt, system_prompt)

    def benchmark(
        self,
        test_prompts: List[str],
        num_runs: int = 3,
    ) -> dict:
        """Benchmark LLM performance.

        Args:
            test_prompts: List of test prompts
            num_runs: Number of runs for averaging

        Returns:
            Dictionary with benchmark results
        """
        import numpy as np

        console.print(f"\n[bold]Benchmarking LLM: {self.config.model.value}[/bold]")
        console.print(f"  Prompts: {len(test_prompts)}")
        console.print(f"  Runs: {num_runs}\n")

        all_times = []
        all_tokens = []

        for run in range(num_runs):
            for prompt in test_prompts:
                start_time = time.time()
                response = self.generate(prompt)
                elapsed = time.time() - start_time

                all_times.append(elapsed)
                all_tokens.append(len(response.split()))  # Approximate token count

        avg_time = np.mean(all_times)
        std_time = np.std(all_times)
        avg_tokens = np.mean(all_tokens)
        tokens_per_sec = avg_tokens / avg_time

        results = {
            'model': self.config.model.value,
            'quantization': self.config.quantization.value if self.config.quantization else 'default',
            'num_prompts': len(test_prompts),
            'num_runs': num_runs,
            'avg_time_seconds': avg_time,
            'std_time_seconds': std_time,
            'avg_tokens_generated': avg_tokens,
            'tokens_per_second': tokens_per_sec,
        }

        console.print(f"[bold]Results:[/bold]")
        console.print(f"  Avg time: {avg_time:.2f}s ± {std_time:.2f}s")
        console.print(f"  Avg tokens: {avg_tokens:.0f}")
        console.print(f"  Throughput: {tokens_per_sec:.1f} tokens/sec\n")

        return results


def check_ollama_status() -> bool:
    """Check if Ollama is running and available.

    Returns:
        True if Ollama is available, False otherwise
    """
    import subprocess

    try:
        result = subprocess.run(
            ['ollama', 'list'],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode == 0:
            console.print("[green]✓ Ollama is running[/green]")
            console.print("\n[bold]Available models:[/bold]")
            console.print(result.stdout)
            return True
        else:
            console.print("[red]✗ Ollama is not responding correctly[/red]")
            return False

    except FileNotFoundError:
        console.print("[red]✗ Ollama is not installed[/red]")
        console.print("[yellow]  Install from: https://ollama.ai[/yellow]")
        return False

    except subprocess.TimeoutExpired:
        console.print("[red]✗ Ollama command timed out[/red]")
        return False

    except Exception as e:
        console.print(f"[red]✗ Error checking Ollama: {e}[/red]")
        return False


def pull_model(model_name: str) -> bool:
    """Pull an Ollama model if not available.

    Args:
        model_name: Name of the model to pull

    Returns:
        True if successful, False otherwise
    """
    import subprocess

    console.print(f"\n[blue]Pulling model: {model_name}[/blue]")
    console.print("[yellow]This may take a few minutes...[/yellow]\n")

    try:
        result = subprocess.run(
            ['ollama', 'pull', model_name],
            capture_output=False,  # Show progress
            text=True,
        )

        if result.returncode == 0:
            console.print(f"\n[green]✓ Model {model_name} pulled successfully[/green]")
            return True
        else:
            console.print(f"\n[red]✗ Failed to pull model {model_name}[/red]")
            return False

    except Exception as e:
        console.print(f"\n[red]✗ Error pulling model: {e}[/red]")
        return False


if __name__ == "__main__":
    # Check Ollama status
    check_ollama_status()

    # Example usage
    from ..config import LLMConfig, LLMModel

    config = LLMConfig(
        model=LLMModel.LLAMA_3_1_8B,
        temperature=0.0,
    )

    try:
        llm_manager = LLMManager(config)

        # Test generation
        test_query = "KVKK nedir?"
        response = llm_manager.generate(test_query)

        console.print(f"\n[bold]Query:[/bold] {test_query}")
        console.print(f"[bold]Response:[/bold] {response}\n")

    except Exception as e:
        console.print(f"\n[red]Could not initialize LLM. Make sure Ollama is running.[/red]")
