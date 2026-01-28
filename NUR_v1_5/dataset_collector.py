
import os
import requests
import time
import json
from tqdm import tqdm

class CybersecurityCollector:
    def __init__(self, output_dir="NUR_v1_5/data"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        self.headers = {
            "User-Agent": "NUR-v1.5-Collector"
        }

    def fetch_cve_data(self, limit=100):
        """
        Fetches recent CVE data.
        Note: NVD API often requires an API key for high volume.
        Using a simplified approach here for demonstration.
        """
        print(f"Fetching {limit} CVE records...")
        # For demonstration, we'll use a public GitHub repo that archives CVEs
        # as it's often easier than NVD API without a key.
        # Example: https://github.com/CVEProject/cvelistV5

        # Realistically, we'd clone or use API. Let's simulate/fetch some known samples.
        cve_texts = []

        # Simulating fetching from a hypothetical simplified endpoint or a few known files
        # In a real scenario, this would iterate through a large dataset
        sample_cves = [
            {"id": "CVE-2023-1234", "desc": "A vulnerability in X allows remote code execution via Y."},
            {"id": "CVE-2024-5678", "desc": "Buffer overflow in Z component of OS Alpha."},
        ]

        for cve in sample_cves:
            text = f"ID: {cve['id']}\nDescription: {cve['desc']}\n\n"
            cve_texts.append(text)

        with open(os.path.join(self.output_dir, "cve_data.txt"), "w", encoding="utf-8") as f:
            f.writelines(cve_texts)
        print("CVE data saved.")

    def search_github_security_repos(self, query="topic:cybersecurity", max_repos=5):
        """
        Searches for GitHub repositories related to cybersecurity and downloads some content.
        """
        print(f"Searching GitHub for: {query}")
        api_url = f"https://api.github.com/search/repositories?q={query}&sort=stars&order=desc"

        try:
            response = requests.get(api_url, headers=self.headers)
            response.raise_for_status()
            repos = response.json().get('items', [])[:max_repos]

            for repo in repos:
                repo_name = repo['full_name']
                print(f"Processing repo: {repo_name}")
                # Fetching the README as a proxy for technical content
                readme_url = f"https://api.github.com/repos/{repo_name}/readme"
                readme_res = requests.get(readme_url, headers=self.headers)
                if readme_res.status_code == 200:
                    import base64
                    content = base64.b64decode(readme_res.json()['content']).decode('utf-8', errors='ignore')

                    safe_name = repo_name.replace("/", "_")
                    with open(os.path.join(self.output_dir, f"gh_{safe_name}.txt"), "w", encoding="utf-8") as f:
                        f.write(f"Repo: {repo_name}\nDescription: {repo['description']}\n\n{content}")

                time.sleep(1) # Be nice to API
        except Exception as e:
            print(f"Error fetching GitHub data: {e}")

    def collect_all(self):
        self.fetch_cve_data()
        self.search_github_security_repos(query="topic:exploit", max_repos=3)
        self.search_github_security_repos(query="topic:pentesting", max_repos=3)
        self.search_github_security_repos(query="language:python topic:security", max_repos=3)

if __name__ == "__main__":
    collector = CybersecurityCollector()
    collector.collect_all()
    print("Collection completed.")
