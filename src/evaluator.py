from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
import yaml
import time
import json
from rich.console import Console
from rich.table import Table
from rich import print as rprint

console = Console()

llm = OllamaLLM(
    model="llama3.2",
    base_url="http://192.168.32.1:11434",
    temperature=0
)

prompt = PromptTemplate(
    input_variables=["question"],
    template="Answer this technical question concisely in 2-3 sentences:\n\n{question}"
)

chain = prompt | llm

def load_dataset(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def evaluate_response(response: str, expected_keywords: list, min_keywords: int) -> dict:
    response_lower = response.lower()
    matched = [kw for kw in expected_keywords if kw.lower() in response_lower]
    score = len(matched) / len(expected_keywords)
    passed = len(matched) >= min_keywords
    return {
        "matched_keywords": matched,
        "total_keywords": len(expected_keywords),
        "matched_count": len(matched),
        "score": round(score, 2),
        "passed": passed
    }

def run_evaluation(dataset_path: str) -> dict:
    dataset = load_dataset(dataset_path)
    questions = dataset['questions']

    console.print(f"\n[bold blue]Running LLM Evaluation[/bold blue]")
    console.print(f"Dataset: {dataset['description']}")
    console.print(f"Total questions: {len(questions)}\n")

    results = []
    total_latency = 0

    for q in questions:
        console.print(f"[yellow]Evaluating {q['id']}:[/yellow] {q['question'][:60]}...")
        start = time.time()
        response = chain.invoke({"question": q['question']})
        latency = round((time.time() - start) * 1000)
        total_latency += latency

        eval_result = evaluate_response(
            response,
            q['expected_keywords'],
            q['min_keywords']
        )

        result = {
            "id": q['id'],
            "category": q['category'],
            "question": q['question'],
            "response": response,
            "latency_ms": latency,
            **eval_result
        }
        results.append(result)

        status = "✅ PASS" if eval_result['passed'] else "❌ FAIL"
        console.print(f"  {status} | Score: {eval_result['score']:.0%} | Latency: {latency}ms")

    # Summary
    passed = sum(1 for r in results if r['passed'])
    avg_latency = round(total_latency / len(results))
    avg_score = round(sum(r['score'] for r in results) / len(results), 2)

    summary = {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(passed / len(results), 2),
        "avg_score": avg_score,
        "avg_latency_ms": avg_latency,
        "results": results
    }

    # Print summary table
    table = Table(title="\nEvaluation Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Total Questions", str(summary['total']))
    table.add_row("Passed", str(summary['passed']))
    table.add_row("Failed", str(summary['failed']))
    table.add_row("Pass Rate", f"{summary['pass_rate']:.0%}")
    table.add_row("Avg Score", f"{summary['avg_score']:.0%}")
    table.add_row("Avg Latency", f"{summary['avg_latency_ms']}ms")
    console.print(table)

    return summary

if __name__ == "__main__":
    summary = run_evaluation("datasets/qa_dataset.yaml")

    # Save results
    with open("eval_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    console.print("\n[green]Results saved to eval_results.json[/green]")

    # Exit with error if pass rate < 70%
    if summary['pass_rate'] < 0.7:
        console.print("[red]❌ Evaluation FAILED: Pass rate below 70% threshold[/red]")
        exit(1)
    else:
        console.print("[green]✅ Evaluation PASSED: Pass rate above 70% threshold[/green]")
        exit(0)
