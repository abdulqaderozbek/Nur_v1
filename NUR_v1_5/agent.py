
import subprocess
import re

class NurAgent:
    def __init__(self, model, tokenizer, device='cuda'):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.special_tokens = {
            "thought": "<|thought|>",
            "action": "<|action|>",
            "observation": "<|observation|>",
            "response": "<|response|>",
            "endoftext": "<|endoftext|>"
        }

    def execute_tool(self, action_str):
        """
        Executes a shell command safely or simulates it.
        For NUR v1.5, we focus on nmap and similar security tools.
        """
        print(f"\033[92m[*] Executing Action: {action_str}\033[0m")

        # Security whitelist for demo
        allowed_tools = ["nmap", "whois", "dig", "ping"]
        tool = action_str.split()[0] if action_str else ""

        if tool not in allowed_tools:
            return f"Error: Tool '{tool}' is not in the allowed list for this agent."

        # Simulating nmap for safety in sandbox
        if tool == "nmap":
            target = action_str.split()[-1]
            return f"Nmap scan report for {target}\nHost is up (0.0012s latency).\nNot shown: 998 closed ports\nPORT   STATE SERVICE\n80/tcp open  http\n443/tcp open https\nDevice type: general purpose"

        try:
            # In a real-world scenario with proper permissions:
            # result = subprocess.run(action_str, shell=True, capture_output=True, text=True, timeout=10)
            # return result.stdout if result.returncode == 0 else result.stderr
            return f"Simulated output for {action_str}: Success. Action recorded."
        except Exception as e:
            return f"Execution error: {str(e)}"

    def run(self, user_input, max_steps=3):
        prompt = f"{user_input}\n{self.special_tokens['thought']}"

        for _ in range(max_steps):
            # 1. Generate Thought
            thought_output = self.generate_until(prompt, self.special_tokens['action'])
            print(f"[Thought]: {thought_output}")

            # 2. Check for Action
            if self.special_tokens['action'] in thought_output:
                # Extract action
                action_match = re.search(f"{re.escape(self.special_tokens['action'])}(.*?){re.escape(self.special_tokens['observation'])}", thought_output, re.S)
                if not action_match:
                    # If model didn't provide observation tag, we'll look for what's after action tag
                    action_cmd = thought_output.split(self.special_tokens['action'])[-1].strip()
                else:
                    action_cmd = action_match.group(1).strip()

                # 3. Execute Tool -> Get Observation
                observation = self.execute_tool(action_cmd)
                print(f"[Observation]: {observation}")

                # Update prompt with observation
                prompt += f"{thought_output}{self.special_tokens['observation']}\n{observation}\n{self.special_tokens['thought']}"
            else:
                # No action, maybe it's ready for response
                final_response = self.generate_until(prompt + self.special_tokens['response'], self.special_tokens['endoftext'])
                print(f"[Response]: {final_response}")
                return final_response

        return "Max steps reached without final response."

    def generate_until(self, prompt, stop_token):
        # This is a placeholder for the actual generation logic using self.model
        # Since the model isn't trained yet, this will be for demonstration/structure.

        # Real implementation would involve:
        # inputs = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        # outputs = self.model.generate(inputs, ...)
        # decoded = self.tokenizer.decode(outputs)

        # Mocking for structural verification:
        if stop_token == self.special_tokens['action']:
            if "scan" in prompt.lower():
                return "I should scan the target to see open ports.\n<|action|> nmap -F 192.168.1.1 <|observation|>"
            return "I have enough information.\n"
        elif stop_token == self.special_tokens['endoftext']:
            return "The scan shows ports 80 and 443 are open, indicating a web server is running."

        return "..."

if __name__ == "__main__":
    # Example usage (with mocked generation)
    agent = NurAgent(None, None)
    agent.run("Scan the server at 192.168.1.1 and tell me what you find.")
