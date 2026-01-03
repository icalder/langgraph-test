import { StateGraph, START, END, Annotation } from "@langchain/langgraph";
import { ChatOllama } from "@langchain/ollama";
import { HumanMessage, AIMessage, BaseMessage, trimMessages } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { ToolNode } from "@langchain/langgraph/prebuilt";
import z from "zod/v3";
import { encodingForModel } from "js-tiktoken";

const kubectl = tool(async ({ args }: { args: string[] }) => {
    const command = new Deno.Command("kubectl", {
      args: args,
    });
    const { code, stdout, stderr } = await command.output();
    const output = new TextDecoder().decode(stdout);
    const error = new TextDecoder().decode(stderr);

    if (code === 0) {
      if (output.trim().length === 0 && error.trim().length > 0) {
          return error;
      }
      return output || "(No output)";
    } else {
      return `Error (code ${code}): ${error}`;
    }
  }, {
    name: "kubectl",
    description: "Execute kubectl commands on a Kubernetes cluster",
    schema: z.object({
      args: z.array(z.string()).describe("Arguments for the kubectl command"),
    }),
  });

// Define the state using Annotation.Root
// This allows us to define a reducer for 'messages' that automatically appends new messages
const AgentState = Annotation.Root({
  jokeSubject: Annotation<string>(),
  joke: Annotation<string>(),
  messages: Annotation<BaseMessage[]> ({
    reducer: (x, y) => x.concat(y),
    default: () => [],
  }),
  shouldStop: Annotation<boolean>({
      reducer: (x, y) => y ?? x ?? false,
      default: () => false,
  }),
});

// https://docs.langchain.com/oss/javascript/integrations/chat/ollama
// ^ includes tool definition examples
const llm = new ChatOllama({
  //baseUrl: "http://localhost:11434",
  baseUrl: "http://localhost:11435",
  //model: "gemma3:12b",
  model: "ministral-3:14b",
});

const tools = [kubectl];
const llmWithTools = llm.bindTools(tools);

// Use js-tiktoken for local token counting to avoid network requests
const enc = encodingForModel("gpt-4o");
const tokenCounter = (messages: BaseMessage[]) => {
  let totalTokens = 0;
  for (const message of messages) {
    const content = typeof message.content === "string" ? message.content : JSON.stringify(message.content);
    totalTokens += enc.encode(content).length;
  }
  return totalTokens;
};

const trimmer = trimMessages({
  maxTokens: 4000, // Adjust based on your model's context window
  strategy: "last",
  tokenCounter: tokenCounter,
  includeSystem: true,
});

function starting(_state: typeof AgentState.State) {
  console.log("Starting the agent...");
  return {};
}

function getJokeSubject(_state: typeof AgentState.State) {
  const jokeSubject = prompt("Enter a joke subject: ");
  if (jokeSubject) {
    return { jokeSubject };
  } else {
    return { jokeSubject: "default subject" };
  }
}

async function generateJoke(state: typeof AgentState.State) {
  const prompt = `Tell me a joke about ${state.jokeSubject}`;
  const response = await llm.invoke(prompt);
  const joke = response.content as string;
  // Return only new messages; the reducer handles the append
  return { 
    joke, 
    messages: [new HumanMessage(prompt), new AIMessage(joke)] 
  };
}

function outputJoke(state: typeof AgentState.State) {
  if (state.joke) {
    console.log(`Here's your joke: ${state.joke}`);
  } else {
    console.log("No joke available.");
  }
  return {};  // No state update needed
}

function getChatInput(state: typeof AgentState.State) {
  const input = prompt("Enter your message (or 'stop' to end): ");
  if (input?.toLowerCase() === "stop") {
    return { shouldStop: true };
  }
  else if (input) {
    return { messages: [new HumanMessage(input)] };
  }
  else {
    return { messages: [new HumanMessage("")] };
  }
}

async function generateChatResponse(state: typeof AgentState.State) {
  // console.log(`DEBUG: History size: ${state.messages.length}`);
  const trimmedMessages = await trimmer.invoke(state.messages);
  const response = await llmWithTools.invoke(trimmedMessages);
  
  if (response.content) {
      console.log(`AI: ${response.content}`);
  }
  return { messages: [response] };
}

function stopping(_state: typeof AgentState.State) {
  console.log("Stopping the agent...");
  return {};
}

const toolNode = new ToolNode(tools);

const agent = new StateGraph(AgentState)
  .addNode("starting", starting)
  .addNode("getJokeSubject", getJokeSubject)
  .addNode("generateJoke", generateJoke)
  .addNode("outputJoke", outputJoke)
  .addNode("getChatInput", getChatInput)
  .addNode("generateChatResponse", generateChatResponse)
  .addNode("tools", toolNode)
  .addNode("stopping", stopping)
  .addEdge(START, "starting")
  .addEdge("starting", "getJokeSubject")
  .addEdge("getJokeSubject", "generateJoke")
  .addEdge("generateJoke", "outputJoke")
  .addEdge("outputJoke", "getChatInput")
  .addConditionalEdges("getChatInput", (state) => state.shouldStop ? "stopping" : "generateChatResponse")
  .addConditionalEdges("generateChatResponse", (state) => {
      const lastMessage = state.messages[state.messages.length - 1];
      if (lastMessage && "tool_calls" in lastMessage && Array.isArray(lastMessage.tool_calls) && lastMessage.tool_calls.length > 0) {
          return "tools";
      }
      return "getChatInput";
  })
  .addEdge("tools", "generateChatResponse")
  .addEdge("stopping", END)
  .compile();

// Learn more at https://docs.deno.com/runtime/manual/examples/module_metadata#concepts
if (import.meta.main) {
  // Increase recursion limit to allow for long chat sessions
  await agent.invoke({ messages: [] }, { recursionLimit: 1000 });
}
