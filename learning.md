The ReAct Blueprint in your Code
Here is exactly how your LangGraph architecture maps to the classic ReAct loop:

1. The Reasoning Phase (reasoner node)
When you call llm_with_tools.invoke(), you are providing the model with a list of tool definitions alongside your history. The Llama model inspects the prompt (e.g., "What is 2 times Narendra Modi's age?") and realizes it does not know his current age.

The Thought: "I need to find Narendra Modi's age first."

The Action: Instead of responding with text to the user, the model outputs a structured payload containing a request to run DuckDuckGoSearchRun with the argument {"query": "Narendra Modi age 2026"}.

2. The Acting Phase (tools node)
Your graph does not stop execution when the LLM outputs a tool call request. The tools_condition edge checks the output. Seeing a tool call, it routes the workflow straight to LangGraph's prebuilt ToolNode. The system takes the model's intent, matches it to your search tool, executes it over the web, and captures the result (the Observation).

3. The Observation Loop ("tools" ➔ "reasoner")
The edge builder.add_edge("tools", "reasoner") completes the cycle. The output of the search is appended to your message history as a ToolMessage. The graph routes execution right back into the reasoner node.

The Second Thought: The model looks at the fresh search data and reasons: "Narendra Modi is 75 years old. Now I need to multiply that by 2."

The Second Action: It triggers a new tool call request: multiply(a=75, b=2).

4. Halting Execution (END)
Once the tool node executes the multiplication and returns 150 back to the model, the model reads the final observation. It reasons that it has fulfilled all requirements. It generates a standard text response ("Narendra Modi is 75 years old, and 2 times his age is 150.") without any tool requests. The tools_condition routes this text output straight to END.

**###########################################################################**
groq.BadRequestError: Error code: 400 - {'error': {'code': 'tool_use_failed', 'failed_generation': '<function=duckduckgo_search{"query": "Narendra Modi age"}</function>\n'}}

When an LLM decides to call a tool, it generates a text payload that the hosting provider's server (Groq) intercepts and parses into clean JSON.
In this case, llama-3.3-70b-versatile attempted to call your search tool, but it hallucinated an invalid XML/JSON wrapper hybrid format: <function=duckduckgo_search{"query": ...}</function>. Groq's server syntax validator immediately rejected this formatting anomaly and threw a 400 bad request error before LangGraph could even attempt to fix it.


This occurs because the model's structural reasoning drifted without tight parameter boundaries. You can resolve this issue by applying three distinct configuration updates to your script:

Even after adding @tool on websearch for duckduckgo we get the above error but when?
**The first step actually worked. The model successfully used your new web_search tool, got Narendra Modi's age (75), looped back to the reasoner node, and then tried to calculate the final answer. However, when it went to call your multiply tool, it format-glitched again, wrapping it in that same invalid <function=...> XML-style tag which Groq's API gateway rejects immediately.**

Adding Temperature(0.0) and including in instructions to use the tools

Without a hard-clamped zero temperature, Llama-3.3-70b on Groq will naturally drift into creative variations in its formatting tokens over a multi-turn conversation.

Option A: Force Strict JSON Tool Calling Mode (Highly Recommended)
You can instruct LangChain to tell the Groq API that tool outputs must strictly conform to the JSON tool calling format. Update your tool binding line to include tool_choice="any" or strict=True

Option B: Downsize to llama3-8b-8192
The larger llama-3.3-70b-versatile model on Groq frequently runs into tokenization alignment issues when generating multi-turn agent payloads. The smaller model, llama3-8b-8192, handles native tool schemas much more cleanly without introducing custom pseudo-XML syntax.

**VERY IMPORTANT**
To understand why setting the temperature to 0.0 fixes this formatting glitch, we have to look at how Large Language Models generate text under the hood and how the temperature parameter changes the underlying mathematics of token selection.

1. The Math: Logits and the Softmax FunctionWhen an LLM is preparing to output the next word (token), it doesn't just choose one immediately. Instead, its final neural network layer calculates a raw numerical score—called a logit—for every single token in its entire vocabulary (often 32,000+ tokens). Higher logits mean the token makes more sense given the current context.

To turn these raw scores into percentages/probabilities, the model passes them through a mathematical function called Softmax. The temperature variable T acts as a scaling factor inside this equation:

p(Xi) = e to the power(Zi/T) / summation of e to the power (Zi/T)

Where:
Zi is the raw logit score for token $i$.
T is the temperature.
P(Xi) is the final probability that token $i$ will be chosen.


2. What Happens at Higher Temperatures (T > 0)

When you leave the temperature at its default setting (usually 0.7 or 1.0), the mathematical distribution stays relatively flat.
If the model is trying to decide the next token for a tool call, the top candidates in its brain might look like this:

{ (Correct JSON format for Groq) ➔ Logit: 12.5
< (Alternative pseudo-XML format) ➔ Logit: 10.2

At $T = 1.0, the probabilities correlate directly to those logits. The correct JSON character might have a 70\% chance of being picked, but that rogue XML character still retains a 20\% chance. Because it's a roll of the dice, the model will occasionally pick the runner-up token.

Once it outputs that single incorrect character (<), the context changes completely. The model is forced to commit to its mistake, leading to the hallucinated <function=multiply...> tag that crashes Groq's strict API validator.3. 

**What Happens at Temperature 0.0 (Greedy Decoding)**

When you set T = 0.0, you are mathematically dividing the logits by zero. To prevent a runtime explosion, the software changes its sampling strategy entirely and switches to Greedy Decoding.

The model completely stops rolling dice or calculating percentages. It bypasses the probability distribution entirely and simply says: "Give me the token with the absolute highest logit score, every single time."

Because these models are heavily fine-tuned via RLHF (Reinforcement Learning from Human Feedback) to output clean tool-calling structures, the correct JSON structural tokens ({, [, keys) consistently hold the highest raw logit values.By clamping the temperature to 0.0, you strip away the model's ability to take creative risks or pick runner-up tokens, forcing it to follow its most reliable, highly-trained structural paths with 100% predictability.