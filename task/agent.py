import json
from copy import deepcopy
from typing import Any

from aidial_client import AsyncDial
from aidial_sdk.chat_completion import Role, Choice, Request, Message, Stage
from pydantic import StrictStr

from task.coordination.gpa import GPAGateway
from task.coordination.ums_agent import UMSAgentGateway
from task.logging_config import get_logger
from task.models import CoordinationRequest, AgentName
from task.prompts import COORDINATION_REQUEST_SYSTEM_PROMPT, FINAL_RESPONSE_SYSTEM_PROMPT
from task.stage_util import StageProcessor

logger = get_logger(__name__)


class MASCoordinator:

    def __init__(self, endpoint: str, deployment_name: str, ums_agent_endpoint: str):
        self.endpoint = endpoint
        self.deployment_name = deployment_name
        self.ums_agent_endpoint = ums_agent_endpoint

    async def handle_request(self, choice: Choice, request: Request) -> Message:
        adial_client: AsyncDial = AsyncDial(
            base_url=self.endpoint,
            api_key=request.api_key,
            api_version='2025-01-01-preview'
        )

        coordination_stage = StageProcessor.open_stage(choice, "Coordination Request")
        coordination_request = await self.__prepare_coordination_request(client=adial_client,
                                                                         request=request)
        coordination_stage.append_content(f"```json\n\r{coordination_request.model_dump_json(indent=2)}\n\r```\n\r")
        StageProcessor.close_stage_safely(coordination_stage)

        agent_step_stage = StageProcessor.open_stage(choice, f"Calling '{coordination_request.agent_name}' Agent")
        agent_step_result = await self.__handle_coordination_request(coordination_request=coordination_request,
                                                                     choice=choice,
                                                                     stage=agent_step_stage,
                                                                     request=request)
        StageProcessor.close_stage_safely(agent_step_stage)

        return await self.__final_response(client=adial_client,
                                           choice=choice,
                                           request=request,
                                           agent_message=agent_step_result)

        #+TODO:
        # 1. Create AsyncDial client (api_version='2025-01-01-preview')
        # 2. Open stage for Coordination Request (StageProcessor will help with that)
        # 3. Prepare coordination request
        # 4. Add to the stage generated coordination request and close the stage
        # 5. Handle coordination request (don't forget that all the content that will write called agent need to provide to stage)
        # 6. Generate final response based on the message from called agent

    async def __prepare_coordination_request(self, client: AsyncDial, request: Request) -> CoordinationRequest:
        response = await client.chat.completions.create(
            messages=self.__prepare_messages(request, COORDINATION_REQUEST_SYSTEM_PROMPT),
            deployment_name=self.deployment_name,
            extra_body={
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response",
                        "schema": CoordinationRequest.model_json_schema()
                    }
                },
            }
        )

        content = json.loads(response.choices[0].message.content)
        return CoordinationRequest.model_validate(content)
        #+TODO:
        # 1. Make call to LLM with prepared messages and COORDINATION_REQUEST_SYSTEM_PROMPT. For GPT model we can use
        #    `response_format` https://platform.openai.com/docs/guides/structured-outputs?example=structured-data and
        #    response will be returned in JSON format. The `response_format` parameter must be provided as extra_body dict
        #    {response_format": {"type": "json_schema","json_schema": {"name": "response","schema": CoordinationRequest.model_json_schema()}}}
        # 2. Get content from response -> choice -> message -> content
        # 3. Load as dict
        # 4. Create CoordinationRequest from result, since CoordinationRequest is pydentic model, you can use `model_validate` method

    def __prepare_messages(self, request: Request, system_prompt: str) -> list[dict[str, Any]]:
        messages = [
            {
                "role": Role.SYSTEM,
                "content": system_prompt,
            }
        ]

        for message in request.messages:
            if message.role == Role.USER and message.custom_content:
                message_copy = deepcopy(message)
                messages.append(
                    {
                        "role": Role.USER,
                        "content": StrictStr(message_copy.content),
                    }
                )
            else:
                messages.append(message.dict(exclude_none=True))

        return messages


        #+TODO:
        # 1. Create array with messages, first message is system prompt and it is dict
        # 2. Iterate through messages from request and:
        #       - if user message that it has custom content and then add dict with user message and content (custom_content should be skipped)
        #       - otherwise append it as dict with excluded none fields (use `dict` method, despite it is deprecated since
        #         DIAL is using pydentic.v1)

    async def __handle_coordination_request(
            self,
            coordination_request: CoordinationRequest,
            choice: Choice,
            stage: Stage,
            request: Request
    ) -> Message:
        match coordination_request.agent_name:
            case AgentName.UMS:
                return await UMSAgentGateway(ums_agent_endpoint=self.ums_agent_endpoint).response(
                    choice=choice,
                    request=request,
                    stage=stage,
                    additional_instructions=coordination_request.additional_instructions,
                )
            case AgentName.GPA:
                return await GPAGateway(endpoint=self.endpoint).response(
                    choice=choice,
                    request=request,
                    stage=stage,
                    additional_instructions=coordination_request.additional_instructions,
                )
            case _:
                raise ValueError(f"Unknown Agent Name: '{coordination_request.agent_name}'")
        #+TODO:
        # Make appropriate coordination requests to to proper agents and return the result

    async def __final_response(
            self, client: AsyncDial,
            choice: Choice,
            request: Request,
            agent_message: Message
    ) -> Message:

        messages = self.__prepare_messages(request=request, system_prompt=FINAL_RESPONSE_SYSTEM_PROMPT)
        user_request = messages[-1]["content"]
        augmented_user_message = f"""
        ## CONTEXT: {agent_message.content}
        
        
        ## USER_REQUEST: {user_request}"""
        messages[-1]["content"] = augmented_user_message

        chunks = await client.chat.completions.create(
            stream=True,
            messages=messages,
            deployment_name=self.deployment_name
        )

        content = ''
        async for chunk in chunks:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    choice.append_content(delta.content)
                    content += delta.content

        return Message(
            role=Role.ASSISTANT,
            content=StrictStr(content),
            custom_content=agent_message.custom_content
        )

        #+TODO:
        # 1. Prepare messages with FINAL_RESPONSE_SYSTEM_PROMPT
        # 2. Make augmentation of retrieved agent response (as context) with user request (as user request)
        # 3. Update last message content with augmented prompt
        # 4. Call LLM with streaming
        # 5. Stream final response to choice
