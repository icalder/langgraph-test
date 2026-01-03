import { StateGraph, START, END, MessagesAnnotation, Annotation } from "@langchain/langgraph";
import { ChatOllama } from "@langchain/ollama";
import { HumanMessage, AIMessage } from "@langchain/core/messages";
import z from "zod/v3";

const AgentState = z.object({
  jokeSubject: z.string(),
  joke: z.string().optional(),
  messages: z.array(z.union([z.instanceof(HumanMessage), z.instanceof(AIMessage)])),
  shouldStop: z.boolean().default(false),
  // llmCalls: z.number().default(0),
});

// https://docs.langchain.com/oss/javascript/integrations/chat/ollama
// ^ includes tool definition examples
const llm = new ChatOllama({
  baseUrl: "http://localhost:11434",
  // baseUrl: "http://localhost:11435",
  //model: "gemma3:12b",
  model: "ministral-3:14b",
});

// Extract the state type for function signatures
type AgentStateType = z.infer<typeof AgentState>;

function starting(_state: AgentStateType) {
  console.log("Starting the agent...");
  return {};
}

function getJokeSubject(_state: AgentStateType) {
  const jokeSubject = prompt("Enter a joke subject: ");
  if (jokeSubject) {
    return { jokeSubject };
  } else {
    return { jokeSubject: "default subject" };
  }
}

async function generateJoke(state: AgentStateType) {
  const prompt = `Tell me a joke about ${state.jokeSubject}`;
  const response = await llm.invoke(prompt);
  const joke = response.content as string;
  return { 
    joke, 
    messages: [...state.messages, new HumanMessage(prompt), new AIMessage(joke)] 
  };
}

function outputJoke(state: AgentStateType) {
  if (state.joke) {
    console.log(`Here's your joke: ${state.joke}`);
  } else {
    console.log("No joke available.");
  }
  return {};  // No state update needed
}

function getChatInput(state: AgentStateType) {
  const input = prompt("Enter your message (or 'stop' to end): ");
  if (input?.toLowerCase() === "stop") {
    return { shouldStop: true };
  } else if (input) {
    return { messages: [...state.messages, new HumanMessage(input)] };
  } else {
    return { messages: [...state.messages, new HumanMessage("")] };
  }
}

async function generateChatResponse(state: AgentStateType) {
  const response = await llm.invoke(state.messages);
  const aiMessage = new AIMessage(response.content as string);
  console.log(`AI: ${aiMessage.content}`);
  return { messages: [...state.messages, aiMessage] };
}

function stopping(_state: AgentStateType) {
  console.log("Stopping the agent...");
  return {};
}

const agent = new StateGraph(AgentState)
  .addNode("starting", starting)
  .addNode("getJokeSubject", getJokeSubject)
  .addNode("generateJoke", generateJoke)
  .addNode("outputJoke", outputJoke)
  .addNode("getChatInput", getChatInput)
  .addNode("generateChatResponse", generateChatResponse)
  .addNode("stopping", stopping)
  .addEdge(START, "starting")
  .addEdge("starting", "getJokeSubject")
  .addEdge("getJokeSubject", "generateJoke")
  .addEdge("generateJoke", "outputJoke")
  .addEdge("outputJoke", "getChatInput")
  .addConditionalEdges("getChatInput", (state: AgentStateType) => state.shouldStop ? "stopping" : "generateChatResponse")
  .addEdge("generateChatResponse", "getChatInput")
  .addEdge("stopping", END)
  .compile();

// Learn more at https://docs.deno.com/runtime/manual/examples/module_metadata#concepts
if (import.meta.main) {
  await agent.invoke({ messages: [] });
}
