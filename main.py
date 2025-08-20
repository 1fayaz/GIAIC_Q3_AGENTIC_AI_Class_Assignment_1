import chainlit as cl
import os
from agents import Agent, RunConfig , AsyncOpenAI, OpenAIChatCompletionsModel,Runner
from dotenv import load_dotenv,find_dotenv

load_dotenv(find_dotenv())

gemini_api_key= os.getenv("GEMINI_API_KEY")

# step 1 Provider

provider = AsyncOpenAI(
   api_key = gemini_api_key ,
   base_url = "https://generativelanguage.googleapis.com/v1beta/openai",

)

# step 2 Model

model= OpenAIChatCompletionsModel(
   model = "gemini-2.0-flash",
   openai_client= provider
   # provider = provider
)

# config defined on the run level

run_config = RunConfig(
   model = model,
   model_provider = provider,
   tracing_disabled= True
)

# step 3: Agent

agent1 = Agent(
   instructions = "You are a helpful assistant",
   name="Helpful Assistant"
)

# # step 4
# result = Runner.run_sync(
#    agent1,
#    input = "What is capital of london?",
#    run_config=run_config 
#    # starting_agent= agent1 {this can be used}
# )

# print(result.final_output)


@cl.on_chat_start
async def handle_chat_start():
   cl.user_session.set("History", [])
   await cl.Message(content="Hello! I'm the Panaversity Support Agent. How can I help you?").send()

@cl.on_message
async def handle_message(message: cl.Message):
   history = cl.user_session.get("history")

   # Standard interface {[]}
   history.append({"role":"user","content": message.content})
   result = await Runner.run(
      agent1,
      input=history,
      run_config=run_config,
   )
   history.append({"role":"assistant", "content":result.final_output})
   cl.user_session.set("history", history)

   await cl.Message(content=result.final_output).send()
