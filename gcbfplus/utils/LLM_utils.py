import datetime
import functools as ft
import os
import jax
import jax.numpy as jnp
import numpy as np
import json
import pytictoc
import re 
import time 
import json, boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError, ProfileNotFound
import matplotlib.pyplot as plt
import base64
import math
import scipy
from gcbfplus.env.utils import get_lidar
from ..utils.graph import GraphsTuple
from ..utils.utils import tree_stack
from .A_star_utils import AStarPlanner
from .kmeans_utils import kmeans
from openai import OpenAI

t = pytictoc.TicToc()

AWS_REGION = (os.environ.get("AWS_DEFAULT_REGION") or os.environ.get("AWS_REGION") or "us-east-1").strip()

astar = AStarPlanner(1, 2)

BEDROCK_MODEL_MAP = {
    "claude-sonnet-3.5": "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "claude-opus-4.1":   "us.anthropic.claude-opus-4-1-20250805-v1:0", 
    "claude-haiku-3":    "anthropic.claude-3-haiku-20240307-v1:0",  
    "opus-3": "us.anthropic.claude-3-opus-20240229-v1:0",
    "sonnet-3": "anthropic.claude-3-sonnet-20240229-v1:0",
}

AWS_PROFILE_MAP = {
    "claude-sonnet-3.5": "MyProfile1",
    "claude-opus-4.1":   "MyProfile1",
    "claude-haiku-3":    "MyProfile1",  
    "opus-3": "MyProfile2",
    "sonnet-3": "MyProfile2",
}


_bedrock_client = None
def _bedrock(model_key):
    """
    Return a cached boto3 'bedrock-runtime' client for the given model key.
    Initializes and caches a Bedrock runtime client using the AWS profile mapped from model_key and the configured region. 
    Subsequent calls return the cached singleton client.
    Args:
        model_key (str): Key used to look up the AWS profile in AWS_PROFILE_MAP to create the client.
    Returns:
        botocore.client.BaseClient: A boto3 client for the 'bedrock-runtime' service.
    Raises:
        RuntimeError: If the specified AWS profile is not found or AWS credentials cannot be located.
    """
    global _bedrock_client
    if _bedrock_client is not None:
        return _bedrock_client
    try:
        session = boto3.Session(profile_name=AWS_PROFILE_MAP[model_key], region_name=AWS_REGION)
        _bedrock_client = session.client("bedrock-runtime", region_name=AWS_REGION)
        return _bedrock_client
    except ProfileNotFound as e:
        raise RuntimeError(
            f"AWS profile '{AWS_PROFILE}' not found. Configure it via `aws configure --profile {AWS_PROFILE}`."
        ) from e
    except NoCredentialsError as e:
        raise RuntimeError("Unable to locate AWS credentials for Bedrock.") from e

def bedrock_claude_call(model_key: str, text: str, image_b64: str | None = None, media_type: str = "image/jpeg", max_tokens: int = 800, temperature: float = 0.0):
    """
    Call an AWS Bedrock Claude-style model to generate text, optionally including an image.
    Returns the model's generated text along with reported input and output token usage.
    Args:
        model_key (str): Key identifying which Bedrock model to use (must be in BEDROCK_MODEL_MAP).
        text (str): Prompt or input text to send to the model.
        image_b64 (str | None): Optional base64-encoded image data to include in the request.
        media_type (str): MIME type of the image (default "image/jpeg").
        max_tokens (int): Maximum number of tokens the model may generate (default 800).
        temperature (float): Sampling temperature for generation (default 0.0).
    Returns:
        tuple[str, int, int]: A tuple containing (generated_text, input_tokens, output_tokens).
    Raises:
        ValueError: If model_key is not found in BEDROCK_MODEL_MAP.
    """
    
    if model_key not in BEDROCK_MODEL_MAP:
        raise ValueError(f"Unknown model '{model_key}'. Pick one of {list(BEDROCK_MODEL_MAP)}")
 
    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [
            {"role": "user", "content": (
                [{"type": "text", "text": text}]
                + ([{"type": "image",
                     "source": {"type": "base64", "media_type": media_type, "data": image_b64}}]
                   if image_b64 else [])
            )}
        ],
    }
    resp = _bedrock(model_key).invoke_model(modelId=BEDROCK_MODEL_MAP[model_key], body=json.dumps(body), contentType="application/json", accept="application/json",)
    payload = json.loads(resp["body"].read())
    out_text = payload["content"][0]["text"]
    usage = payload.get("usage", {})
    return out_text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))

def encode_image(image_path):
    """
    Encode an image file as a base64 string.
    Args:
        image_path (str): Path to the image file to read and encode.
    Returns:
        str: Base64-encoded representation of the image bytes, decoded to a UTF-8 string.
    """
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def create_init_prompt(num_incontext, modality, preset=False, model='llm'):
    """
    Create the initial prompt for the LLM model.
    Args:
        num_incontext: the number of in-context examples
        preset: whether to use a preset prompt
    Returns:
        log_message: the log message
        log_dir: the log directory
    """
    modality_str = ['vlm', 'llm']
    file_name = 'LLM_traj_tests'
    if modality in modality_str:
        if preset:
            log_dir = f"{'LLM_files'}/num_incontext_{num_incontext}/{file_name}/{modality}"
        else:
            log_dir = f"{'LLM_files'}/random_num_incontext_{num_incontext}/{file_name}/{modality}"
    else:
        if preset:
            log_dir = f"{'LLM_files'}/num_incontext_{num_incontext}/{file_name}"
        else:
            log_dir = f"{'LLM_files'}/random_num_incontext_{num_incontext}/{file_name}"
    
    
    os.makedirs(log_dir, exist_ok=True)
    if model == 'llm':
        prompt_file = 'LLM_files/LLM_in_context_prompts_llm.txt'
    else:
        prompt_file = 'LLM_files/LLM_in_context_prompts_vlm.txt'

    with open(prompt_file, "r") as f:
        prompt = f.read()

    prompts = prompt.split("\n")

    log_message = []
    system_message = {"role": "system", "content": "You are a helpful assistant for multi-robot deadlock resolution situations designed to provide an answer as a JSON object."}
    log_message.append(system_message)
    for p in prompts:
        log_message.append({"role": "user", "content": p})
        
    return log_message, log_dir

class LLM_utils:
    def __init__(        self,
        num_agents,
        num_waypoints=0,
        use_local_leader=False,
        use_normalized_data=False,
        leader_model=None,
        modality = None,
        LLM_calls=1,
        leader_assign_count=0,
        keep_mode=20,
        t_mode=0,
        num_runtime_incontext_prompts=0,
        num_incontext_prompts=0,
        log_dir=None,
        use_cot=False,
        collect_incontext_data=False,
        collect_vlm_incontext_data=False,
        vlm_example_prompts= None,
        use_N_obs=-1,
        area_size=None,
        use_rrt=False,
    ):  
        self.num_agents = num_agents
        self.n_agent = num_agents
        self.num_waypoints = num_waypoints
        self.use_local_leader = use_local_leader
        self.use_normalized_data = use_normalized_data
        self.leader_model = leader_model
        self.modality = modality
        self.LLM_calls = LLM_calls
        self.leader_assign_count = leader_assign_count
        self.t_mode = t_mode
        self.keep_mode = keep_mode
        self.log_dir = log_dir
        self.num_runtime_incontext_prompts = num_runtime_incontext_prompts
        self.num_incontext_prompts = num_incontext_prompts
        self.use_cot = use_cot
        self.collect_incontext_data = collect_incontext_data
        self.collect_vlm_incontext_data = collect_vlm_incontext_data
        self.vlm_example_prompts = vlm_example_prompts
        self.xm = []
        self.xM = []
        self.ym = []
        self.yM = []
        self.all_obs = []
        self.all_graphs = []
        self.far_agent_indices = jnp.arange(num_agents)
        self.waypoints = -1
        self.fig_count = 0
        self.leaders = -1
        self.assignments = jnp.zeros((num_agents,)).astype(jnp.int32)
        self.main_leader = -1
        self.iter = 0
        self.use_N_obs = use_N_obs
        self.area_size = area_size
        self.use_RRT = use_rrt
        
        if self.collect_incontext_data:
            incontext_file = 'LLM_files/RRT_LLM_in_context_prompts_' + str(num_agents) + '.txt'
            
            self.incontext_file = incontext_file
        else:
            self.incontext_file = None


    def find_samples_astar(self, graph, num_agents, leader, all_obs=[], all_obs_x=[], all_obs_y=[]):
        """
        Find a collision-free waypoint sequence for the leader using an A* planner and visualize the scene.
        Plots agents, goals and rectangular obstacles, calls an A* grid planner (coordinates scaled by 20),
        saves a figure to self.log_dir and returns the computed path (or a fallback straight-line sampling),
        a success flag and the sampling time.
        Args:
            graph: object providing agent states and goals (expects graph.type_states(start, num_agents) -> array and graph.xg -> goals array).
            num_agents (int): number of agents in the graph.
            leader: index-like object (supports .item()) identifying the leader agent.
            all_obs (list, optional): list of obstacle center positions [[x, y], ...]. If empty, a default arena block is used.
            all_obs_x (list, optional): obstacle x-coordinates (used/extended for the A* planner).
            all_obs_y (list, optional): obstacle y-coordinates (used/extended for the A* planner).
        Returns:
            tuple:
                path (np.ndarray): (N,2) array of waypoints in world coordinates. If A* failed, returns a linear interpolation between leader and goal.
                success_flag (int): 1 if A* returned a path, 0 if fallback points were used.
                sample_time (float): elapsed time (seconds) spent computing the sample/path.
        Side effects:
            - Creates and saves a plot of the scene to f"{self.log_dir}/sample_{self.fig_count}.png".
            - Increments self.fig_count.
            - Uses an internal astar.planning(grid-scaled coordinates) call; the function scales coordinates by a factor of 20 for the planner.
        """
        
        agent_states = graph.type_states(0, num_agents)
        goals = graph.xg
        leader_state = agent_states[leader.item()]
        leader_goal = goals[leader.item()]
        if len(all_obs) == 0:
            obs_center = jnp.array([self.xM + self.xm, self.ym + self.yM]) / 2
            obs_center = obs_center.T
            obs_width = jnp.array([self.xM - self.xm]) * 0.9
            obs_height = jnp.array([self.yM - self.ym]) * 0.9
        else:
            obs_center = np.array(all_obs)
            obs_width = np.ones(len(all_obs)) * 0.1
            obs_width = obs_width[None, :]
            obs_height = np.ones(len(all_obs)) * 0.1
            obs_height = obs_height[None, :]
        
        _, ax = plt.subplots()
        
        ax.set_aspect('equal')
        ax.scatter(agent_states[:, 0], agent_states[:, 1], c='b', label='Agent')
        ax.scatter(goals[:, 0], goals[:, 1], c='g', label='Goal')
        for i in range(len(obs_center)):
            ax.add_patch(plt.Rectangle((obs_center[i][0] - obs_width[0, i] / 2, obs_center[i][1] - obs_height[0, i] / 2), obs_width[0, i], obs_height[0, i], fill=True, color='k'))
        
        # This is a grid world environment with obstacles shown in black rectangular blocks. Can you provide a concise description of the obstacles in a JSON format {"Id": Id, "Location": (x,y), "Length": L, "Orientation": o} where "Location" is the location of the starting of the obstacle, "Length" its length and "Orientation" is horizontal or vertical.  Please provide a description for all the obstacles in the image. 
        
        plt.legend()
        plt.tight_layout()
        plt.grid('both')
        fig_path = self.log_dir
    
        t.tic()

        all_obs_x += [0., self.area_size * 20]
        all_obs_y += [0., self.area_size * 20]
        
        path_x, path_y = astar.planning(int(leader_state[0]*20), int(leader_state[1] * 20), int(leader_goal[0]*20), int(leader_goal[1]*20), all_obs_x, all_obs_y)
        
        if path_x is None:
            c= np.arange(0, 1, 0.1)
            points = np.array([leader_state + c[i] * (leader_goal - leader_state) for i in range(len(c))])
            

            self.fig_count += 1
            sample_time = t.tocvalue()
            return points, 0, sample_time
        else:
            path_x.reverse()
            path_y.reverse()
            path = np.array([path_x, path_y]).T / 20

        points = path
        if len(points) < 5:
            c= np.arange(0, 1, 0.1)
            points_add = np.array([leader_state + c[i] * (leader_goal - leader_state) for i in range(len(c))])
            points = np.concatenate([points, points_add], axis=0)
            
        sample_time = t.tocvalue()
        ax.plot(points[:, 0], points[:, 1], c='r', label='Leader Path')
        
        plt.legend()
        
        plt.savefig(f"{fig_path}/sample_{self.fig_count}.png")
        plt.close()
        self.fig_count += 1
            
        return path, 1, sample_time
    
    def check_response(self, completion):
        """
        Checks if the provided completion string contains a valid JSON object.
        Args:
            completion (str): The string to be checked for a JSON object.
        Returns:
            tuple: A tuple containing the extracted JSON string and a count indicating 
                   the validity of the JSON (10 for valid JSON, 0 for invalid).
        """
        completion = completion.replace(' ', '')
        completion = completion.replace('\n', '')
        completion = completion.replace("'", '"')
        if '{' in completion and '}' in completion:
            
            count = len(completion)
            start = completion.index('{')
            while completion[start+1] != '"':
                completion = completion[start+1:]
                start = completion.index('{')
                if len(completion) == 1:
                    count = 0
                    break
                else:
                    count = len(completion)
            if count == 0:
                return completion, count
            end = completion.index('}')
            
            json_strings = completion[start:end+1]
            json_strings = json_strings.replace("\n", '')
            json_strings = json_strings.replace("(", '[')
            json_strings = json_strings.replace(")", ']')
            try:
                _ = json.loads(json_strings)
                count = 10
                print('a json response')
            except:
                print('not a json response')
                count = 0
        else:
            json_strings = ''
            count = 0
        
        return json_strings, count

    def generate_current_grid(self, graph, agent_states=None, goals=None, all_obs=[], leader=-1):
        """
        Generates a grid visualization of agent states, goals, and obstacles in a given graph.
        Args:
            graph: The graph containing agent and goal information.
            agent_states (optional): Current states of the agents. Defaults to None.
            goals (optional): Target goals for the agents. Defaults to None.
            all_obs (list, optional): List of obstacles in the environment. Defaults to an empty list.
            leader (int, optional): Index of the leader agent. Defaults to -1.
        Returns:
            str: File path of the saved grid visualization image.
        """
        num_agents = self.num_agents
        if agent_states is None:
            agent_states = graph.type_states(0, num_agents)
        if goals is None:
            goals = graph.xg
        agent_goal_dist = jnp.linalg.norm(agent_states[:, :2] - goals[:, :2], axis=1)
        
        close_agent_mask = jnp.array([True])
        xg = goals
        x = agent_states[:, 0]
        y = agent_states[:, 1]
        if leader == -1:
            if self.use_local_leader and close_agent_mask.any():
                
                
                far_agent_mask = agent_goal_dist > 0.5
                far_agent_indices = jax.numpy.where(far_agent_mask)
                
                no_obs_in_path_agents = []
                
                
                    
                obs_i = jnp.unique(jnp.array(all_obs).round(2), axis=0)
                if len(obs_i) == 0:
                    no_obs_in_path_agents = jax.numpy.arange(num_agents)
                else:
                    for i in range(self.num_agents):
                    
                        obs_dir = obs_i - jnp.array([x[i], y[i]])
                        goal_dir = xg[i] - jnp.array([x[i], y[i]])
                        obs_dir = obs_dir / (jax.numpy.linalg.norm(obs_dir, axis=0) + 1e-6)
                        goal_dir = goal_dir / (jax.numpy.linalg.norm(goal_dir, axis=0) + 1e-6)
                        obs_dot_goal = jax.numpy.dot(obs_dir, goal_dir)
                        obs_dot_goal_max = jax.numpy.max(obs_dot_goal)
                        
                        if obs_dot_goal_max > 0.1:
                            no_obs_in_path_agents.append(i)
                
                agents_for_prompt = jax.numpy.array(no_obs_in_path_agents)

                far_agent_indices = jax.numpy.intersect1d(far_agent_indices[0], agents_for_prompt)
            else:
                far_agent_indices = jax.numpy.arange(num_agents)
        else:
            far_agent_indices = jnp.array([jax.numpy.array([leader]).squeeze()])
            
        far_agent_count = len(far_agent_indices)
        if far_agent_count == 0:
            far_agent_indices = jax.numpy.arange(num_agents)
            
        _, ax = plt.subplots()
        if len(all_obs) == 0:
            obs_center = jnp.array([self.xM + self.xm, self.ym + self.yM]) / 2
            obs_center = obs_center.T
            obs_width = jnp.array([self.xM - self.xm]) * 0.9
            obs_height = jnp.array([self.yM - self.ym]) * 0.9
        else:
            if self.use_N_obs > -1:
                
                all_obs = all_obs[-self.use_N_obs:]
            all_obs = jnp.array(all_obs).round(2)
            all_obs = jnp.unique(all_obs, axis=0).tolist()
            obs_center = np.array(all_obs)
            obs_width = np.ones(len(all_obs)) * 0.1
            obs_width = obs_width[None, :]
            obs_height = np.ones(len(all_obs)) * 0.1
            obs_height = obs_height[None, :]
        agent_states = agent_states[far_agent_indices]
        goals = goals[far_agent_indices]
        
        min_x = np.min(agent_states[:, 0])
        min_x = np.min([min_x, np.min(goals[:, 0])])
        min_x = np.min([min_x, np.min(obs_center[:, 0] - obs_width[0, :])]) - 0.2
        max_x = np.max(agent_states[:, 0])
        max_x = np.max([max_x, np.max(goals[:, 0])])
        max_x = np.max([max_x, np.max(obs_center[:, 0] + obs_width[0, :])]) + 0.2
        min_y = np.min(agent_states[:, 1])
        min_y = np.min([min_y, np.min(goals[:, 1])])
        min_y = np.min([min_y, np.min(obs_center[:, 1] - obs_height[0, :])]) - 0.2
        max_y = np.max(agent_states[:, 1])
        max_y = np.max([max_y, np.max(goals[:, 1])])
        max_y = np.max([max_y, np.max(obs_center[:, 1] + obs_height[0, :])]) + 0.2
        
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)
        
        
        ax.set_aspect('equal', adjustable='box')
        ax.scatter(agent_states[:, 0], agent_states[:, 1], c='b', label='Agent')
        ax.scatter(goals[:, 0], goals[:, 1], c='g', label='Goal')
        for i in range(len(obs_center)):
            ax.add_patch(plt.Rectangle((obs_center[i][0] - obs_width[0, i] / 2, obs_center[i][1] - obs_height[0, i] / 2), obs_width[0, i], obs_height[0, i], fill=True, color='k'))
        
        plt.grid('both')
        fig_path = self.log_dir
        plt.tight_layout()
        fig_path = os.path.join(fig_path, 'current_grid' + str(self.fig_count) + '.jpg')
        
        self.fig_count += 1
        plt.savefig(fig_path,bbox_inches='tight',pad_inches=0, transparent=True)
        
        plt.close()
        return fig_path

    def claude_bedrock_response(self, prompt, model_key, graph, all_obs=[]):
        """
        Generates waypoints based on a prompt and model response using Bedrock Claude.
        Args:
            prompt (list): A list of prompts to be processed.
            model_key (str): The key for the model to be used.
            graph: An object representing the graph structure.
            all_obs (list, optional): A list of observations. Defaults to an empty list.
        Returns:
            tuple: A tuple containing the waypoints (jnp.array), input tokens (int), 
                   output tokens (int), and the time taken for the LLM response (float).
        """

        # 1) Build the text portion from your existing prompt list
        prompts = []
        for p in prompt:
            if isinstance(p, str):
                p = json.loads(p.replace('"', "`").replace("'", '"').replace('`', "'"))
            prompts.append(p)
        vlm_msgs = prompts[:-1]
        str_prompt = ''.join(p['content'] for p in vlm_msgs)

        goals = graph.xg
        agent_states = graph.type_states(0, self.n_agent)

        # 2) Single-leader (or clustered) handling — same pattern as GPT
        in_tokens = out_tokens = 0
        LLM_time = 0.0
        import time, io, base64
        from PIL import Image

        def _encode_path_to_b64(path: str):
            with open(path, "rb") as f:
                return base64.b64encode(f.read()).decode("utf-8"), (
                    "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
                )

        if (self.main_leader > -1) or (self.leaders == -1):
            if self.main_leader == -1:
                leader = -1
                agent_indices = jnp.arange(self.n_agent)
            else:
                leader = self.main_leader
                agent_indices = jnp.array([leader])

            image_path = self.generate_current_grid(graph, all_obs=all_obs, leader=leader)
            img_b64, media_type = _encode_path_to_b64(image_path)

            t0 = time.time()
            out_text, in_tok, out_tok = bedrock_claude_call(
                model_key=model_key, text=str_prompt, image_b64=img_b64, media_type=media_type,
                max_tokens=512, temperature=0.0
            )
            LLM_time += (time.time() - t0)
            in_tokens += in_tok; out_tokens += out_tok

            leader_id, waypoints = self.LLM_leader_waypoint_fn(out_text, graph, self.num_agents)
            if self.main_leader == -1 and (leader_id is not None):
                self.main_leader = leader_id

            if waypoints is None or len(waypoints) == 0:
                c = np.linspace(0.0, 1.0, max(2, self.num_waypoints))
                leader = self.main_leader if self.main_leader != -1 else 0
                waypoints = jnp.array([
                    goals[leader] + (1.0 - ci) * (agent_states[leader] - goals[leader]) for ci in c
                ])

            if len(waypoints) < self.num_waypoints:
                leader_goal = goals[self.main_leader if self.main_leader != -1 else 0]
                waypoints = jnp.concatenate(
                    [waypoints, jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoints), axis=0)]
                )
            else:
                waypoints = waypoints[:self.num_waypoints]
            waypoints = waypoints[None, ...]
        else:
            # clustered variant (mirrors your GPT flow); keep it simple unless you need clustering now
            raise NotImplementedError("Clustered multi-leader Bedrock Claude path not wired yet.")

        # Log raw text for debugging (like your GPT path)
        with open(f"{self.log_dir}/log_message.txt", "a") as f:
            f.write(str(out_text) + "\n")

        return waypoints, in_tokens, out_tokens, LLM_time  

    def gpt_response_llm(self, prompt, model, LLM_calls=1, all_obs=[], json_output=True, graph=None):
        """
        Generates a response from a specified GPT model based on the provided prompts and agent states.
        Args:
            prompt (list): A list of prompts to send to the model.
            model (str): The model identifier (e.g., 'gpt-4-turbo-2024-04-09').
            LLM_calls (int, optional): Number of calls to the LLM (default is 1).
            all_obs (list, optional): Additional observations (default is an empty list).
            json_output (bool, optional): Flag to indicate if the output should be in JSON format (default is True).
            graph (object, optional): Graph object containing agent states and goals (default is None).
        Returns:
            tuple: A tuple containing waypoints (array), input token count (int), output token count (int), and LLM processing time (float).
        """
        prompts = []
        response_ = {}
        response_["prompt_token_count"] = 0
        response_["generation_token_count"] = 0

        # clean prompt list
        for prompt_i in prompt:
            if type(prompt_i) == str:
                prompt_i = json.loads(prompt_i.replace('"', "`").replace("'", '"').replace('`', "'"))
            prompts.append(prompt_i)

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        log_dir = self.log_dir
        LLM_time = 0

        if model in ['gpt-4-turbo-2024-04-09', 'gpt-3.5-turbo-1106', 'gpt-5']:
            if self.main_leader > -1 or self.leaders == -1:
                agent_states = graph.type_states(0, self.n_agent)

                if self.main_leader == -1:
                    agent_indices = jnp.arange(self.n_agent)
                    leader = -1
                else:
                    leader = self.main_leader
                    agent_indices = jnp.array([leader])

                goal_states = graph.xg
                goals = goal_states

                if model == 'gpt-5':
                    return_message, in_tokens, out_tokens, LLM_time = self.gpt_client_llm(
                        prompts, model, client, json_output, LLM_calls, agent_indices, agent_states, goal_states
                    )
                else:
                    response, LLM_time = self.gpt_client_llm(
                        prompts, model, client, json_output, LLM_calls, agent_indices, agent_states, goal_states
                    )
                    in_tokens = response.usage.prompt_tokens
                    out_tokens = response.usage.completion_tokens
                    return_message = response.choices[0].message.content

                leader_id, waypoints = self.LLM_leader_waypoint_fn(return_message, graph, self.num_agents)

                if self.main_leader == -1 and leader_id is not None:
                    leader = leader_id
                    self.main_leader = leader

                if waypoints is None:
                    c = np.arange(0, 1, 0.2)
                    waypoints = np.array([
                        goals[leader] + c[i] * (agent_states[leader] - goals[leader]) for i in range(len(c))
                    ])

                if len(waypoints) < self.num_waypoints:
                    leader_goal = goals[leader]
                    waypoints = jnp.concatenate(
                        [waypoints,
                        jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoints), axis=0)],
                        axis=0
                    )

                with open(f"{log_dir}/log_message.txt", "a") as f:
                    f.write(str(return_message))
                    f.write('\n')

                waypoints = waypoints[None, ...]

            else:
                in_tokens = 0
                out_tokens = 0
                num_clusters = max(self.assignments) + 1
                waypoints = jnp.zeros((num_clusters, self.num_waypoints, 2))

                for i in range(num_clusters):
                    agent_indices = jnp.where(self.assignments == i)[0]
                    agent_states_i = graph.type_states(0, len(agent_indices))
                    goals_i = graph.xg[agent_indices]
                    leader = agent_indices[self.leaders[i]]

                    if model == 'gpt-5':
                        return_message, in_tokens, out_tokens, LLM_time_cluster = self.gpt_client_llm(
                            prompts, model, client, json_output, LLM_calls, agent_indices, agent_states, goal_states
                        )
                    else:
                        response, LLM_time_cluster = self.gpt_client_llm(
                            prompts, model, client, json_output, LLM_calls, agent_indices, agent_states, goal_states
                        )
                        in_tokens = response.usage.prompt_tokens
                        out_tokens = response.usage.completion_tokens
                        return_message = response.choices[0].message.content

                    LLM_time += LLM_time_cluster
                    _, waypoint = self.LLM_leader_waypoint_fn(return_message, graph, len(agent_indices))

                    if len(waypoint) < self.num_waypoints:
                        leader_goal = goals_i[self.leaders[i]]
                        waypoint = jnp.concatenate(
                            [waypoint,
                            jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoint), axis=0)],
                            axis=0
                        )
                    else:
                        waypoint = waypoint[:self.num_waypoints]

                    waypoints = waypoints.at[i].set(waypoint)

                    with open(f"{log_dir}/log_message.txt", "a") as f:
                        f.write(str(return_message))
                        f.write('\n')

        return waypoints, in_tokens, out_tokens, LLM_time

    def gpt_client_llm(self, prompt, model, client, json_output, LLM_calls, agent_indices, agent_states, goal_states):
        """
        Sends a prompt to a specified GPT model and retrieves the response.
        Args:
            prompt (list): A list of messages to send to the model.
            model (str): The model to use for generating the response.
            client: The client used to interact with the model.
            json_output (bool): Flag indicating if the output should be in JSON format.
            LLM_calls (int): The number of calls made to the LLM.
            agent_indices (list): Indices of agents involved in the conversation.
            agent_states (list): Current states of the agents.
            goal_states (list): Desired goal states for the agents.
        Returns:
            tuple: A tuple containing the generated text output, input tokens count, output tokens count, and elapsed time.
        """
        prompt = prompt[:-1]
        new_prompt = self.get_new_prompt(agent_states, goal_states, agent_indices)
        message = {"role": "user", "content": new_prompt}
        prompt.append(message)

        if model == "gpt-5":
            start_t = time.time()

            # convert prompt list → single string right here
            merged = ""
            for m in prompt:
                role = m.get("role", "user")
                content = m.get("content", "")
                merged += f"{role.upper()}: {content}\n"

            response = client.responses.create(
                model="gpt-5",
                reasoning={"effort": "low"},
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": merged},
                    ],
                }],
            )

            elapsed = time.time() - start_t
            in_tokens = response.usage.input_tokens
            out_tokens = response.usage.output_tokens

            text_out = getattr(response, "output_text", None)
            if not text_out:
                parts = []
                for item in getattr(response, "output", []) or []:
                    for c in getattr(item, "content", []) or []:
                        if getattr(c, "type", "") in ("output_text", "text"):
                            parts.append(getattr(c, "text", ""))
                text_out = "".join(parts).strip()

            return text_out, in_tokens, out_tokens, elapsed

        else:
            if LLM_calls == 1:
                tmp = 0.0
                if 'gpt-4' in model:
                    model = 'gpt-4-turbo-2024-04-09'
            else:
                if 'gpt-4' in model:
                    model = 'gpt-4-turbo-2024-04-09'
                    tmp = 0.7
                else:
                    tmp = 1.0

            print('prompting LLM with model: ', model, ' and temperature: ', tmp)
            t.tic()

            if tmp == 0.0:
                response = client.chat.completions.create(
                    model=model,
                    messages=prompt,
                    temperature=tmp,
                    seed=100,
                    response_format={"type": "json_object"} if json_output else None,
                    max_tokens=1000,
                )
            else:
                response = client.chat.completions.create(
                    model=model,
                    messages=prompt,
                    temperature=tmp,
                    response_format={"type": "json_object"} if json_output else None,
                    max_tokens=1000,
                )

            LLM_time = t.tocvalue()
            return response, LLM_time

    def gpt_vlm_response(self, prompt, model, LLM_calls=1, all_obs=[], json_output=True, graph=None):
        """
        Generates waypoints for agents based on their states and goals using a specified language model.
        Args:
            prompt (list): A list of prompts to guide the model's response.
            model (str): The model to use for generating responses (e.g., 'gpt-4o', 'gpt-4o-mini', 'gpt-5').
            LLM_calls (int, optional): Number of calls to the language model. Defaults to 1.
            all_obs (list, optional): Additional observations to consider. Defaults to an empty list.
            json_output (bool, optional): Flag to indicate if the output should be in JSON format. Defaults to True.
            graph (object, optional): Graph object containing agent and goal information.
        Returns:
            tuple: A tuple containing waypoints (array), input tokens (int), output tokens (int), and LLM processing time (float).
        """

        # Normalize prompt list
        prompts = []
        for prompt_i in prompt:
            if isinstance(prompt_i, str):
                prompt_i = json.loads(prompt_i.replace('"', "`").replace("'", '"').replace('`', "'"))
            prompts.append(prompt_i)

        # Allowed models
        if model not in ('gpt-4o', 'gpt-4o-mini', 'gpt-5'):
            raise ValueError(
                f"Unsupported model '{model}'. Use only 'gpt-4o', 'gpt-4o-mini', or 'gpt-5'."
            )

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        log_dir = self.log_dir
        LLM_time = 0.0
        in_tokens = 0
        out_tokens = 0

        vlm_msgs = prompts[:-1]
        str_prompt = ''.join(p['content'] for p in vlm_msgs)
        str_prompt += (
            'The agent locations and their respective goal locations are described below '
            'to help you choose the leader and waypoints.'
        )

        goals = graph.xg
        agent_states = graph.type_states(0, self.n_agent)

        # Single-leader or clustered handling (your existing logic preserved)
        if (self.main_leader > -1) or (self.leaders == -1):
            if self.main_leader == -1:
                agent_indices = jnp.arange(self.n_agent)
                leader = -1
            else:
                leader = self.main_leader
                agent_indices = jnp.array([leader])

            image = self.generate_current_grid(graph, all_obs=all_obs, leader=leader)
            response, in_tok, out_tok, t_vlm = self.gpt_client_vlm(
                str_prompt, model, client, agent_states, goals, agent_indices, image
            )
            LLM_time += t_vlm
            in_tokens += in_tok
            out_tokens += out_tok

            leader_id, waypoints = self.LLM_leader_waypoint_fn(response, graph, self.num_agents)
            if self.main_leader == -1 and (leader_id is not None):
                leader = leader_id
                self.main_leader = leader

            if waypoints is None:
                c = np.arange(0, 1, 0.2)
                waypoints = np.array([
                    goals[leader] + c[i] * (agent_states[leader] - goals[leader]) for i in range(len(c))
                ])

            if len(waypoints) < self.num_waypoints:
                leader_goal = goals[leader]
                waypoints = jnp.concatenate(
                    [waypoints,
                    jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoints), axis=0)
                    .squeeze().reshape(-1, 2)],
                    axis=0
                )
            else:
                waypoints = waypoints[:self.num_waypoints]

            with open(f"{log_dir}/log_message.txt", "a") as f:
                f.write(str(response))
                f.write('\n')

            waypoints = waypoints[None, ...]
        else:
            num_clusters = int(max(self.assignments)) + 1
            waypoints = jnp.zeros((num_clusters, self.num_waypoints, 2))
            for i in range(num_clusters):
                agent_indices = jnp.where(self.assignments == i)[0]
                agent_states_i = agent_states[agent_indices]
                goals_i = goals[agent_indices]
                num_agents_i = len(agent_indices)
                leader = agent_indices[self.leaders[i]]

                image = self.generate_current_grid(graph, all_obs=all_obs, leader=leader)
                response, in_tok, out_tok, t_vlm = self.gpt_client_vlm(
                    str_prompt, model, client, agent_states_i, goals_i, agent_indices, image
                )
                LLM_time += t_vlm
                in_tokens += in_tok
                out_tokens += out_tok

                _, waypoint = self.LLM_leader_waypoint_fn(response, graph, num_agents_i)
                if waypoint is None or len(waypoint) == 0:
                    leader_goal = goals[leader]
                    c = np.linspace(0.0, 1.0, max(2, self.num_waypoints))
                    waypoint = jnp.array([
                        leader_goal + (1.0 - ci) * (agent_states[leader] - leader_goal) for ci in c
                    ])

                if len(waypoint) < self.num_waypoints:
                    leader_goal = goals[agent_indices[self.leaders[i]]]
                    waypoint = jnp.concatenate(
                        [waypoint,
                        jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoint), axis=0)],
                        axis=0
                    )
                else:
                    waypoint = waypoint[:self.num_waypoints]
                waypoints = waypoints.at[i].set(waypoint)

                with open(f"{log_dir}/log_message.txt", "a") as f:
                    f.write(str(response))
                    f.write('\n')

        return waypoints, in_tokens, out_tokens, LLM_time

    def gpt_client_vlm(self, str_prompt, model, client, agent_states, goals, agent_indices, image):
        """
        Send a text prompt and an image to a multimodal GPT model and return the model's text reply,
        token usage counts, and elapsed request time. Supports chat-style GPT-4o/GPT-4o-mini and the
        Responses-style GPT-5.
        Args:
            str_prompt (str): The natural-language prompt to send to the model.
            model (str): The model identifier to use ("gpt-4o", "gpt-4o-mini", or "gpt-5").
            client: An API client exposing chat.completions.create for chat models and responses.create for GPT-5.
            agent_states: Context/state for calling code (passed through but not used directly by this function).
            goals: Task/goal metadata (passed through but not used directly by this function).
            agent_indices: Agent index metadata (passed through but not used directly by this function).
            image (str or PIL.Image.Image): Either a filesystem path to an image or a PIL Image object to attach.
        Returns:
            tuple: (text_out, in_tokens, out_tokens, elapsed)
                text_out (str): The textual content of the model's response (may be empty string if none).
                in_tokens (int): Number of input/prompt tokens attributed to the request (0 if unavailable).
                out_tokens (int): Number of output/completion tokens attributed to the response (0 if unavailable).
                elapsed (float): Round-trip time in seconds for the API call.
        Raises:
            TypeError: If image is not a path string or a PIL.Image.Image instance.
            ValueError: If an unsupported model string is provided.
        """

        import base64
        import io
        from PIL import Image
        import time

        # --- Encode the image ---
        if isinstance(image, str):
            with open(image, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            media_type = "image/jpeg" if image.lower().endswith((".jpg", ".jpeg")) else "image/png"
        elif isinstance(image, Image.Image):
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
            media_type = "image/png"
        else:
            raise TypeError("image must be path or PIL.Image.Image")

        image_data_url = f"data:{media_type};base64,{img_b64}"

        # --- ChatCompletions multimodal format (GPT-4o) ---
        messages = [
            {"role": "system", "content": "You are a helpful waypoint planner for mobile robots."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": str_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
                ],
            },
        ]

        start_t = time.time()

        # --------------------------
        #  GPT-4o / GPT-4o-mini path
        # --------------------------
        if model in ("gpt-4o", "gpt-4o-mini"):
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                max_tokens=512,
            )

            elapsed = time.time() - start_t

            # ChatCompletion token usage
            in_tokens = getattr(response.usage, "prompt_tokens", 0)
            out_tokens = getattr(response.usage, "completion_tokens", 0)

            # ChatCompletion response format
            text_out = response.choices[0].message.content

            return text_out, in_tokens, out_tokens, elapsed

        # --------------------------
        #  GPT-5 path (Responses API)
        # --------------------------
        elif model == "gpt-5":
            response = client.responses.create(
                model="gpt-5",
                reasoning={"effort": "low"},
                input=[{
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": str_prompt},
                        {"type": "input_image", "image_url": image_data_url},
                    ],
                }],
            )

            elapsed = time.time() - start_t

            # Responses API token usage
            in_tokens = response.usage.input_tokens
            out_tokens = response.usage.output_tokens

            # Responses API text field
            text_out = getattr(response, "output_text", None)
            if not text_out:
                parts=[]
                for item in getattr(r, "output", []) or []:
                    for c in getattr(item, "content", []) or []:
                        if getattr(c, "type", "") in ("output_text","text"):
                            parts.append(getattr(c, "text", ""))
                text_out = "".join(parts).strip()

            return text_out, in_tokens, out_tokens, elapsed

        # Any other model = unsupported
        else:
            raise ValueError(f"Unsupported model {model} in gpt_client_vlm.")
        
    def get_new_prompt(self, agent_states, goals, agent_indices):
        """
        Constructs a formatted prompt string describing the current environment, agents, goals, and obstacles.
        This prompt is intended for downstream use (e.g., LLM input) and encodes agent states, goal locations,
        observable obstacles (with widths/heights), and the number of waypoints.
        Args:
            agent_states (array-like or jnp.ndarray): Array of agent states with at least two columns [x, y].
                Expected shape (N_agents, >=2). Only agents indexed by agent_indices are included in the prompt.
            goals (array-like or jnp.ndarray): Array-like of per-agent goal locations. Each goal entry should be
                indexable (e.g., goals[i][0] is used for the goal x/y in the current implementation).
            agent_indices (sequence of int or jnp.ndarray): Indices of agents (into agent_states and goals) to
                include in the prompt.
        Notes:
            - This method also reads several instance attributes from self: xm, xM, ym, yM (obstacle positions/boxes),
              use_N_obs (limits number of obstacles considered), iter (environment iteration ID), and num_waypoints.
            - The returned string encodes fields such as environment ID, number of agents, safety/connectivity radii,
              individual agent current states and goals, obstacle positions and sizes, and the number of waypoints.
        Returns:
            str: A single formatted prompt string describing the environment suitable for LLM consumption.
        """
        new_prompt = ''
        xm = self.xm
        xM = self.xM
        ym = self.ym
        yM = self.yM
        if self.use_N_obs > -1:
            xm = xm[-self.use_N_obs:]
            xM = xM[-self.use_N_obs:]
            ym = ym[-self.use_N_obs:]
            yM = yM[-self.use_N_obs:]
            
        obs = jnp.array([xm, ym])
        obs = obs.T
        obs_w = xM - xm
        obs_h = yM - ym
            
        iter = self.iter
        x = agent_states[:, 0]
        y = agent_states[:, 1]
        xg = goals
        new_prompt = '***Env:' + str(iter)
        new_prompt += '***Number of agents***1' 
        new_prompt +='***Safety radius***0.05***Connectivity radius***0.5***'
        new_prompt += 'Agents'
        j = 0
        far_agent_indices = agent_indices.tolist()
        for i in far_agent_indices:
            new_prompt += '***AgentId***' + str(j + 1) + '***current state***(' + '{:.2f}'.format(x[i].item()) + ',' + '{:.2f}'.format(y[i].item()) + ')***goal location***(' + '{:.2f}'.format(xg[i][0].item()) + ',' + '{:.2f}'.format(xg[i][0].item()) + ')' 
            j += 1
            
        new_prompt += '***obstacles***['
        obs_for_prompts = obs
        
        
        if type(obs_for_prompts) == list:
            obs_for_prompts = jnp.array(obs_for_prompts)
        len_obs = len(obs_for_prompts)
        for i in range(len_obs):
            new_prompt += '(x=' + '{:.2f}'.format(obs_for_prompts[i][0].item()) + ', y=' + '{:.2f}'.format(obs_for_prompts[i][1].item())
            new_prompt +=  ', w=' + '{:.2f}'.format(obs_w[i].item()) + ',h=' + '{:.2f}'.format(obs_h[i].item()) + ')'
            if i < len_obs - 1:
                new_prompt += ','

        if new_prompt[-1] == ',':
            new_prompt = new_prompt[:-1]
            
        if new_prompt[-1] != '[':
            new_prompt += ']'
        else:
            new_prompt += 'None]'
        
        new_prompt += '***Number of waypoints***' + str(self.num_waypoints)

        return new_prompt
    
    def claude3_response(self, graph, prompt, model_key):
        """
        Function that calls the opus-3 model for LLM response.
        Generate waypoints for agents by composing prompts, calling a Claude3 LLM (via AWS Bedrock), and parsing the LLM response.
        Builds the full prompt (including in-context examples), selects/creates a Bedrock client based on model_key and AWS profile, 
        queries the LLM, extracts leader and waypoint information, and returns waypoints along with token and timing usage. 
        Handles both a single/global leader and per-cluster leaders depending on self.leaders/self.assignments.
        Args:
            self: The instance containing configuration and helpers used by this method (expects attributes like
                  num_incontext_prompts, num_runtime_incontext_prompts, log_dir, main_leader, leaders, n_agent,
                  num_agents, num_waypoints, assignments, claude3_client_llm, LLM_leader_waypoint_fn, get_new_prompt, etc.).
            graph: Graph-like object providing agent state and goal information. Expected to implement:
                   - type_states(agent_type, n): returns agent state array for the requested agents
                   - xg: array-like of agent goal positions
            prompt: Iterable of prompt fragments (each fragment may be a JSON string or a dict-like object with a 'content' field).
                    The method will combine these fragments with in-context examples and a generated new prompt describing agent states/goals.
            model_key: Key/name used to look up the Bedrock model and (optionally) an AWS profile mapping.
        Returns:
            tuple: (waypoints, in_tokens, out_tokens, LLM_time)
                - waypoints: jax.numpy array of shape (clusters_or_1, num_waypoints, 2) containing waypoint coordinates for each cluster/leader.
                - in_tokens: int, total input token count consumed by LLM calls.
                - out_tokens: int, total output token count returned by LLM calls.
                - LLM_time: float, cumulative time spent on LLM calls (seconds).
        Side effects:
            - May update self.main_leader (if a leader is discovered by the LLM).
            - Appends raw LLM responses to a log file at "{self.log_dir}/log_message.txt".
            - Uses/depends on global mappings like BEDROCK_MODEL_MAP and AWS_PROFILE_MAP and makes boto3 Bedrock Runtime client calls.
        """

        model = BEDROCK_MODEL_MAP[model_key]
        log_dir = self.log_dir
        if self.num_incontext_prompts + self.num_runtime_incontext_prompts > 0:
            prompt = prompt[:-1]
            example_prompts = prompt[-2*(self.num_incontext_prompts + self.num_runtime_incontext_prompts):]
            prompt = prompt[:-2*(self.num_incontext_prompts + self.num_runtime_incontext_prompts)]
        else:
            example_prompts = []
            prompt = prompt[:-1]
                

        profile = AWS_PROFILE_MAP.get(model_key)
        if profile:
            session = boto3.Session(profile_name=profile, region_name=AWS_REGION)
            client = session.client('bedrock-runtime', region_name=AWS_REGION)
        else:
            client = boto3.client('bedrock-runtime', region_name=AWS_REGION)

        str_prompts = ''
        LLM_time = 0
        for prompt_i in prompt:
            if type(prompt_i) == str:
                prompt_i = json.loads(prompt_i.replace('"', "`").replace("'", '"'))
                prompt_i = prompt_i['content'].replace('`', '"')
                str_prompts += prompt_i
            else:
                str_prompts += prompt_i['content']

        if self.main_leader > -1 or self.leaders == -1:
            agent_states = graph.type_states(0, self.n_agent)
            goals = graph.xg
            if self.main_leader == -1:
                
                
                agent_indices = jnp.arange(self.n_agent)
                leader = -1
            else:
                leader = self.main_leader
                agent_indices = jnp.array([leader])
            
            new_prompt = self.get_new_prompt(agent_states, goals, agent_indices)
            str_prompts += new_prompt
            response, in_tokens, out_tokens, LLM_time = self.claude3_client_llm(str_prompts, model, client, example_prompts, new_prompt)
            leader_id, waypoints = self.LLM_leader_waypoint_fn(response, graph, self.num_agents)
            if self.main_leader == -1 and leader_id is not None:
                leader = leader_id
                self.main_leader = leader_id
            
            if waypoints is None:
                c = np.arange(0, 1, 0.2)
                waypoints = np.array([goals[leader] + c[i] * (agent_states[leader] - goals[leader]) for i in range(len(c))])
            if len(waypoints) < self.num_waypoints:
                leader_goal = goals[leader]
                waypoints = jnp.concatenate([waypoints, jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoints), axis=0).squeeze().reshape(-1,2)], axis=0)
            with open(f"{log_dir}/log_message.txt", "a") as f:
                f.write(str(response))
                f.write('\n')
            waypoints = waypoints[None, ...]
        else:
            in_tokens = 0
            out_tokens = 0
            num_clusters = max(self.assignments) + 1
            waypoints = jnp.zeros((num_clusters, self.num_waypoints, 2))
            for i in range(num_clusters):
                agent_indices = jnp.where(self.assignments == i)[0]
                agent_states_i = graph.type_states(0, len(agent_indices))
                goals_i = graph.xg[agent_indices]
                leader = agent_indices[self.leaders[i]]
                new_prompt = self.get_new_prompt(agent_states_i, goals_i, agent_indices)
                str_prompts += new_prompt
                response, in_token, out_token, LLM_time_clusters = self.claude3_client_llm(str_prompts, model, client, example_prompts, new_prompt)
                in_tokens += in_token
                out_tokens += out_token
                LLM_time += LLM_time_clusters
                _, waypoint = self.LLM_leader_waypoint_fn(response, graph, len(agent_indices))
                if len(waypoint) < self.num_waypoints:
                    leader_goal = goals_i[self.leaders[i]]
                    waypoint = jnp.concatenate([waypoint, jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoint), axis=0)], axis=0)
                else:
                    waypoint = waypoint[:self.num_waypoints]
                waypoints = waypoints.at[i].set(waypoint)
                with open(f"{log_dir}/log_message.txt", "a") as f:
                    f.write(str(response))
                    f.write('\n')        
        
        return waypoints, in_tokens, out_tokens, LLM_time
    
    def claude3_client_llm(self, str_prompts, model, client, example_prompts, new_prompt):
        """
        Generate a completion from the Claude/Bedrock-style client, optionally including example
        prompt/response pairs and retrying with increasing temperature until a valid result is produced.
        Args:
            self: Instance reference.
            str_prompts (str): The primary user prompt text to send to the model.
            model (str): Model identifier to pass to client.invoke_model.
            client: Client object providing an invoke_model(modelId, body) method (e.g., Bedrock wrapper).
            example_prompts (list): Optional list of example prompts/answers (strings or dicts) to include as demonstration pairs.
            new_prompt (str): Final user prompt appended after any example prompts.
        Returns:
            tuple: (completion, prompt_token_count, generation_token_count, LLM_time)
                completion (str): The text returned by the model after validation.
                prompt_token_count (int): Cumulative input/token usage across all attempts.
                generation_token_count (int): Cumulative output/token usage across all attempts.
                LLM_time (float): Elapsed time (in seconds) spent performing the LLM calls.
        Notes:
            - The function builds a message list compatible with the target API, optionally inserts example
              user/assistant pairs, and retries with increasing temperature (and short sleeps) until a
              non-empty, validated response is returned or retry limits are reached.
            - Validation/cleanup of the model output is performed via self.check_response.
        """
        claude_prompt = [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": str_prompts}],
                        }
                    ]
        if len(example_prompts) > 0:
            claude_prompt.append(
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": 'Okay, please provide the examples and their correct answers as reference for the new scenario.'}],
                }
            )
            prompt_ind = 0

            for prompt_i in example_prompts:
                str_assistant_prompts = ''
                str_user_prompts = ''
                if type(prompt_i) == str:
                    prompt_i = json.loads(prompt_i.replace('"', "`").replace("'", '"'))
                    prompt_i = prompt_i['content'].replace('`', '"')
                    if prompt_ind % 2 == 0:
                        str_user_prompts += prompt_i
                    else: 
                        str_assistant_prompts += prompt_i
                else:
                    if prompt_ind % 2 == 0:
                        str_user_prompts += prompt_i['content']
                    else:
                        str_assistant_prompts += prompt_i['content']
                
                
                if prompt_ind % 2 == 0:
                    claude_prompt.append(
                                {
                                    "role": "user",
                                    "content": [{"type": "text", "text": str_user_prompts}],
                                }
                            )
                else:
                    claude_prompt.append(
                                {
                                    "role": "assistant",
                                    "content": [{"type": "text", "text": str_assistant_prompts}],
                                }
                            )
                prompt_ind += 1
            
            str_final_prompt = new_prompt
            claude_prompt.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": str_final_prompt}],
                }
            )
        count = -1
        num_calls = 0
        response_ = {}
        response_["prompt_token_count"] = 0
        response_["generation_token_count"] = 0
        time.sleep(5)
        t.tic()
        while count < 5 and num_calls < 10:
            print('try number: ', num_calls + 1)
            
            print('Prompting LLM with model: ', model, ' and temperature: ', num_calls / 10)
            body = {
                        "anthropic_version": "bedrock-2023-05-31",
                        "max_tokens": 100,
                        "messages": claude_prompt,
                        "temperature": num_calls / 10,
                    }
        
            response = client.invoke_model(
                modelId=model, body=json.dumps(body)
            )
            
            num_calls += 1
            result = json.loads(response.get("body").read())
            input_tokens = result["usage"]["input_tokens"]
            output_tokens = result["usage"]["output_tokens"]
            output_list = result.get("content", [])
            output = output_list[0]["text"]
            count = len(output)
            response_["generation"] = output
            response_["prompt_token_count"] += input_tokens
            response_["generation_token_count"] += output_tokens
            response = response_
            completion = output
            if len(completion) == 0:
                print('empty completion')
                count = 0
                time.sleep(5)
                
            
            completion, count = self.check_response(completion)
        LLM_time = t.tocvalue()
        return completion, response_["prompt_token_count"], response_["generation_token_count"], LLM_time
    
    def vlm_response(self, prompt, model_key, graph, all_obs=[]):
        """
        Generate leader selection and waypoints by querying a VLM/LLM service and processing the environment state.
        This method builds a text prompt from the provided message sequence, prepares an AWS Bedrock client based on model_key,
        renders a current grid image, and calls an external VLM/LLM helper to obtain a leader and waypoint suggestions. It
        handles both a single global leader mode and a clustered/assignment-based multi-leader mode, post-processes waypoint
        counts, logs the raw LLM response, and accumulates token and time usage metrics.
        Args:
            prompt (list): A list of message dicts (each with a 'content' field). The last element is trimmed before concatenation.
            model_key (str): Key used to map to a Bedrock model id and optionally an AWS profile.
            graph (object): Environment/graph object providing agent states and goals via methods/attributes like type_states and xg.
            all_obs (list, optional): Additional observations passed to visualization/rendering (default: []).
        Returns:
            tuple:
                waypoints (jnp.ndarray): Array of shape (num_clusters_or_1, num_waypoints, 2) containing waypoint coordinates.
                in_tokens (int): Number of input tokens consumed by the LLM calls.
                out_tokens (int): Number of output tokens produced by the LLM calls.
                LLM_time (float): Cumulative wall-clock time spent waiting for LLM/VLM responses.
        """
        log_dir = self.log_dir

        modelid = BEDROCK_MODEL_MAP[model_key]

        profile = AWS_PROFILE_MAP.get(model_key)
        if profile:
            session = boto3.Session(profile_name=profile, region_name=AWS_REGION)
            client = session.client('bedrock-runtime', region_name=AWS_REGION)
        else:
            client = boto3.client('bedrock-runtime', region_name=AWS_REGION)

        prompt = prompt[:-1]
        str_prompt = ''
        for p in prompt:
            str_prompt += p['content']
        str_prompt += 'The agent locations and their respective goal locations are described below to help you choose the leader and waypoints. '
                    
        agent_states = graph.type_states(0, self.n_agent)
        goals = graph.xg
        
        
        LLM_time = 0
        if self.main_leader > -1 or self.leaders == -1:
            agent_states = graph.type_states(0, self.n_agent)
            if self.main_leader == -1:
                
                
                agent_indices = jnp.arange(self.n_agent)
                leader = -1
            else:
                leader = self.main_leader
                agent_indices = jnp.array([leader])
            image = self.generate_current_grid(graph, all_obs=all_obs, leader=leader)
            response, in_tokens, out_tokens, LLM_time = self.claude_client_vlm(agent_states, goals, image, modelid, client, str_prompt, agent_indices)
            leader_new, waypoints = self.LLM_leader_waypoint_fn(response, graph, self.num_agents)
            if self.main_leader == -1 and leader_new is not None:
                leader = leader_new
                self.main_leader = leader
            
            if waypoints is None:
                c = np.arange(0, 1, 0.2)
                waypoints = np.array([goals[leader] + c[i] * (agent_states[leader] - goals[leader]) for i in range(len(c))])
            if len(waypoints) < self.num_waypoints:
                leader_goal = goals[leader]
                add_waypoints = jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoints), axis=0).squeeze().reshape(-1,2)
                waypoints = jnp.concatenate([waypoints, add_waypoints], axis=0)
            with open(f"{log_dir}/log_message.txt", "a") as f:
                f.write(str(response))
                f.write('\n')
            waypoints = waypoints[None, ...]
        else:
            in_tokens = 0
            out_tokens = 0
            num_clusters = max(self.assignments) + 1
            waypoints = jnp.zeros((num_clusters, self.num_waypoints, 2))
            LLM_time = 0
            for i in range(num_clusters):
                agent_indices = jnp.where(self.assignments == i)[0]
                agent_states_i = agent_states[agent_indices]
                num_agents = len(agent_indices)
                goals_i = goals[agent_indices]
                leader = agent_indices[self.leaders[i]]
                image = self.generate_current_grid(graph, all_obs=all_obs, leader=leader)
                response, in_token, out_token, LLM_time_cluster = self.claude_client_vlm(agent_states_i, goals_i, image, modelid, client, str_prompt, jnp.array([leader]))
                in_tokens += in_token
                out_tokens += out_token
                LLM_time += LLM_time_cluster
                _, waypoint = self.LLM_leader_waypoint_fn(response, graph, num_agents)
                if len(waypoint) < self.num_waypoints:
                    leader_goal = goals[agent_indices[self.leaders[i]]]
                    waypoint = jnp.concatenate([waypoint, jnp.repeat(leader_goal[None, :], self.num_waypoints - len(waypoint), axis=0)], axis=0)
                else:
                    waypoint = waypoint[:self.num_waypoints]
                waypoints = waypoints.at[i].set(waypoint)
                with open(f"{log_dir}/log_message.txt", "a") as f:
                    f.write(str(response))
                    f.write('\n')
        return waypoints, in_tokens, out_tokens, LLM_time
 
    def claude_client_vlm(self, agent_states, goals, image, modelid, client, str_prompt, agent_indices):
        """
        Compose a multimodal prompt (text + image) describing selected agent states and goals,
        optionally include in-context example prompts, call a VLM via the provided client,
        and return the model's text response with token usage and timing.
        Args:
            agent_states (torch.Tensor or np.ndarray): Array of agent positions (N x 2) from which selected indices are read.
            goals (torch.Tensor or np.ndarray): Array of goal positions (N x 2) corresponding to agents.
            image (PIL.Image, np.ndarray or bytes): Image to include with the prompt; will be base64-encoded prior to sending.
            modelid (str): Identifier of the model to invoke on the client.
            client: API client exposing an invoke_model(modelId, body=...) method used to call the VLM.
            str_prompt (str): Base textual prompt or prefix to prepend to any constructed prompt content.
            agent_indices (Iterable[int]): Iterable of indices indicating which agents to include in the composed prompt.
        Returns:
            tuple: (response_text, prompt_token_count, generation_token_count, elapsed_time_seconds)
                response_text (str): Generated textual completion returned by the model.
                prompt_token_count (int): Number of input/prompt tokens consumed by the request.
                generation_token_count (int): Number of tokens produced by the model.
                elapsed_time_seconds (float): Elapsed time spent performing the VLM request (wall-clock seconds).
        Notes:
            - If self.vlm_example_prompts and self.num_incontext_prompts are set, in-context examples are prepended.
            - The method retries the model call (with changing temperature) up to a fixed number of attempts on failure.
            - Side effects: may update or consume self.vlm_example_prompts and accumulates token counts in the returned values.
        """
        j = 0
        
        final_prompt = ''
        for i in agent_indices:
            i = agent_indices[0]
        
            x = agent_states[i, 0]
            y = agent_states[i, 1]
            final_prompt += '***AgentId***' + str(j + 1) + '***current state***(' + '{:.1f}'.format(x.item()) + ',' + '{:.1f}'.format(y.item()) + ')'
            final_prompt += '***goal location***(' + '{:.1f}'.format(goals[i, 0].item()) + ',' + '{:.1f}'.format(goals[i, 1].item()) + ')'
            j += 1
        
        print('Last prompt: ', final_prompt)
        
        
        base64_image = encode_image(image)
        attempt = 0  
        response_ = {}
        response_["prompt_token_count"] = 0
        response_["generation_token_count"] = 0

        if self.vlm_example_prompts is not None and self.num_incontext_prompts > 0:
            prompt_0 = self.vlm_example_prompts[0]
            message = [{
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": str_prompt + prompt_0['content'][0]['text'],
                                },
                            ],
                        }]
            
            message_new = {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Please provide the examples and their correct responses.",
                                },
                            ],
                        }
            message.append(message_new)
            vlm_example_prompts = self.vlm_example_prompts[1:]
            j = 0
            for prompt_i in vlm_example_prompts:
                if j % 2 == 0:
                    message_new = {
                                "role": "user",
                                "content": prompt_i['content'],
                            }
                else:
                    message_new = {
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "text",
                                        "text": str(prompt_i['content']),
                                    },
                                ],
                            }
                j += 1
                message.append(message_new)
            message_last = {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": final_prompt,
                                },
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": base64_image,
                                    },
                                },
                            ],
                        }
            message.append(message_last)
            
            
            
        else:
            str_prompt = str_prompt + final_prompt
            message = [{
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": str_prompt,
                                },
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/jpeg",
                                        "data": base64_image,
                                    },
                                },
                            ],
                        }]
            
            
            
        
        t.tic()
        while attempt < 10:
            try:
                request_body = {
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 200,
                    "temperature": attempt / 10,
                    "messages": message,
                }
                response = client.invoke_model(
                    modelId=modelid,
                    body=json.dumps(request_body),)
            except:
                attempt += 1
                print('error in response')
                time.sleep(5)
                continue
            result = json.loads(response.get("body").read())
            input_tokens = result["usage"]["input_tokens"]
            output_tokens = result["usage"]["output_tokens"]
            output_list = result.get("content", [])
            completion, count = self.check_response(output_list[0]["text"])
            if count == 0:
                print('empty completion')
                attempt += 1
            else:
                attempt = 100
            
            response_["generation"] = completion
            response_["prompt_token_count"] += input_tokens
            response_["generation_token_count"] += output_tokens

            response = response_
            return_message = completion
        LLM_time = t.tocvalue()
        print('VLM response: ',response)
        return return_message, response_["prompt_token_count"], response_["generation_token_count"], LLM_time
    
    def get_response(self, prompt, model, LLM_calls=1, json_output=True, graph=None, all_obs=[]):
        """
        Get the response from the LLM model given the prompt.
        Args:
            prompt: the prompt to be sent to the LLM model
            model: the model to be used for the LLM
            LLM_calls: the number of calls to the LLM model
            fixed_prompts: the fixed prompts to be used for the LLM model (problem description and in-context examples)
            new_prompt: the new prompt to be used for the LLM model (current deadlock environment description)
            graph: the graph to be used for the data for LLM model
        Returns:
            return_message: JSON output with leader assignment from the LLM model
            response: the complete response object from the LLM model
        """
        _vlm_models_internal = {
            'anthropic.claude-3-opus-20240229-v1:0', 
            'anthropic.claude-3-sonnet-20240229-v1:0', 
            'gpt-5',
            'claude-opus-4.1', 'claude-sonnet-3.5', 'claude-haiku-3'
        }        
        LLM_time = 0

        if 'vlm' in self.modality:
            if model == 'gpt-5':
                waypoints, in_tokens, out_tokens, LLM_time = self.gpt_vlm_response(prompt, model, LLM_calls, all_obs, json_output, graph)
            elif model == 'gpt-4o':
                waypoints, in_tokens, out_tokens, LLM_time = self.gpt_vlm_response(prompt, model, LLM_calls, all_obs, json_output, graph)
            elif model == 'gpt-4o-mini':
                waypoints, in_tokens, out_tokens, LLM_time = self.gpt_vlm_response(prompt, model, LLM_calls, all_obs, json_output, graph)
            elif model == 'claude-opus-4.1':
                waypoints, in_tokens, out_tokens, LLM_time = self.claude_bedrock_response(prompt, model_key=model, graph=graph, all_obs=all_obs)        
            elif model == 'claude-sonnet-3.5':
                waypoints, in_tokens, out_tokens, LLM_time = self.claude_bedrock_response(prompt, model_key=model, graph=graph, all_obs=all_obs)        
            elif model == 'claude-haiku-3':
                waypoints, in_tokens, out_tokens, LLM_time = self.claude_bedrock_response(prompt, model_key=model, graph=graph, all_obs=all_obs)        
            elif model == 'opus-3':
                waypoints, in_tokens, out_tokens, LLM_time  = self.vlm_response(prompt, model, graph, all_obs)
            elif model == 'sonnet-3':
                waypoints, in_tokens, out_tokens, LLM_time  = self.vlm_response(prompt, model, graph, all_obs)

        elif 'llm' in self.modality:
            if model == 'opus-3':
                waypoints, in_tokens, out_tokens, LLM_time= self.claude3_response(graph, prompt, model)
            elif model == 'gpt-3.5-turbo-1106':
                waypoints, in_tokens, out_tokens, LLM_time = self.gpt_response_llm(prompt, model, LLM_calls, all_obs, json_output, graph)
            elif model == 'gpt-4-turbo-2024-04-09':
                waypoints, in_tokens, out_tokens, LLM_time = self.gpt_response_llm(prompt, model, LLM_calls, all_obs, json_output, graph)
            elif model == 'gpt-5':
                waypoints, in_tokens, out_tokens, LLM_time = self.gpt_response_llm(prompt, model, LLM_calls, all_obs, json_output, graph)
        else:
            NotImplementedError(f"Model {model} not supported.")
        
        return waypoints, in_tokens, out_tokens, LLM_time

    def get_info_single_graph(self, graph):
        """
        Get the information of a single graph.
        Args:
            graph: the graph to get the information from
            n_agent: the number of agents in the graph
        Returns:
            agent_states: the states of the agents in the graph
            global_goal_states: the global goal states of the agents in the graph
            temp_goal_states: the temporary goal states of the agents in the graph
            connectivity: the connectivity of the agents in the graph
            lidar_data: the lidar data of the agents in the graph
        """
        n_agent = self.n_agent
        agent_states = graph.type_states(0, n_agent)
        global_goal_states = graph.xg
        temp_goal_states = graph.type_states(1, n_agent)
        connectivity = graph.connectivity
        obstacles = graph.env_states.obstacle
        get_lidar_vmap = jax.vmap(
            jax.jit(ft.partial(
                get_lidar,
                obstacles=obstacles,
                num_beams=32,
                sense_range=0.5,
            ))
        )
        lidar_data = get_lidar_vmap(agent_states)
        return agent_states, global_goal_states, temp_goal_states, connectivity, lidar_data

    def create_user_prompt_fn(self, graph, n_agent, iter, num_waypoints, all_obs=[], use_local_leader=False, use_normalized_data=False):
        """
        Create the user prompt for the LLM model.
        Args:
            graph: the graph to create the user prompt from
            n_agent: the number of agents in the graph
            iter: the iteration number
            use_local_leader: whether to use a local leader
            deadlock_graphs: the deadlock graphs
            use_normalized_data: whether to use normalized data
        Returns:
            message: the user prompt message
            far_agent_indices: the indices of the far agents
        """
        num_agents = n_agent
        
        agent_states = graph.type_states(0, num_agents)
        global_goal_states = graph.xg
        agent_states = agent_states[:, :2]

        
        x = agent_states[:, 0]
        y = agent_states[:, 1]
        if len(all_obs) == 0:
            xm = self.xm
            xM = self.xM
            ym = self.ym
            yM = self.yM
            obs = jnp.array([xm, ym])
            obs = obs.T
            obs_w = xM - xm
            obs_h = yM - ym
        else:
            obs = jnp.array(all_obs)
            obs_w = jnp.ones(len(all_obs)) * 0.1
            obs_h = jnp.ones(len(all_obs)) * 0.1

        
        mean_x = jax.numpy.mean(x)
        mean_y = jax.numpy.mean(y)
        if not use_normalized_data:
            mean_x = 0.0
            mean_y = 0.0

        agent_states = agent_states - jnp.array([mean_x, mean_y])
        obs = obs - jnp.array([mean_x, mean_y])
        global_goal_states = global_goal_states - jnp.array([mean_x, mean_y])

        x = agent_states[:, 0]
        y = agent_states[:, 1]
        
        xg = global_goal_states
        
        agent_goal_dist = jax.numpy.linalg.norm(xg - agent_states, axis=-1)

        
        
        close_agent_mask = np.array([True])
        
        if use_local_leader and close_agent_mask.any():
            leader = jnp.argmin(agent_goal_dist)
            far_agent_indices = jnp.array([leader])            
        else:
            far_agent_indices = jax.numpy.arange(num_agents)

        far_agent_count = len(far_agent_indices)
        
        new_prompt = '***Env:' + str(iter)
        new_prompt += '***Number of agents***' + str(far_agent_count)
        new_prompt +='***Safety radius***0.05***Connectivity radius***0.5***'
        new_prompt += 'Agents'
        j = 0
        far_agent_indices = far_agent_indices.tolist()
        for i in far_agent_indices:
            new_prompt += '***AgentId***' + str(j + 1) + '***current state***(' + '{:.2f}'.format(x[i].item()) + ',' + '{:.2f}'.format(y[i].item()) + ')***goal location***(' + '{:.2f}'.format(xg[i][0].item()) + ',' + '{:.2f}'.format(xg[i][0].item()) + ')' 
            j += 1
            
        new_prompt += '***obstacles***['
        obs_for_prompts = obs
        
        
        if type(obs_for_prompts) == list:
            obs_for_prompts = jnp.array(obs_for_prompts)
        len_obs = len(obs_for_prompts)
        for i in range(len_obs):
            new_prompt += '(x=' + '{:.2f}'.format(obs_for_prompts[i][0].item()) + ', y=' + '{:.2f}'.format(obs_for_prompts[i][1].item())
            new_prompt +=  ', w=' + '{:.2f}'.format(obs_w[i].item()) + ',h=' + '{:.2f}'.format(obs_h[i].item()) + ')'
            if i < len_obs - 1:
                new_prompt += ','

        if new_prompt[-1] == ',':
            new_prompt = new_prompt[:-1]
            
        if new_prompt[-1] != '[':
            new_prompt += ']'
        else:
            new_prompt += 'None]'
        
        new_prompt += '***Number of waypoints***' + str(num_waypoints)

        message = {"role": "user", "content": new_prompt}

        return message, jnp.array(far_agent_indices)

    def find_bounding_box(self, obs, r, xm, xM, ym, yM):
        """
        Compute axis-aligned bounding boxes that cluster 2D obstacle points, expanding boxes by a margin r and merging/recursing as needed.
        Args:
            obs (array-like[list[tuple[float, float]] or ndarray]): Sequence of 2D obstacle coordinates [(x, y), ...].
            r (float): Characteristic size/margin used to expand and connect nearby obstacles when forming boxes.
            xm (array-like or list): Existing array/list of minimum x bounds for precomputed boxes (empty to start fresh).
            xM (array-like or list): Existing array/list of maximum x bounds for precomputed boxes (empty to start fresh).
            ym (array-like or list): Existing array/list of minimum y bounds for precomputed boxes (empty to start fresh).
            yM (array-like or list): Existing array/list of maximum y bounds for precomputed boxes (empty to start fresh).
        Returns:
            tuple: Four 1-D arrays (x_min, x_max, y_min, y_max) giving the clustered bounding box coordinates.
                   Each array has the same length N equal to the number of resulting boxes; empty inputs produce empty arrays.
        """
        if len(obs) == 0:
            return xm, xM, ym, yM
        
        if len(xm) == 0:
            obs = np.array(obs)
            x_min = []
            x_max = []
            y_min = []
            y_max = []
            while len(obs) > 0:
                obs_i = obs[0]
                x_min_i = obs_i[0] - r / 2
                x_max_i = obs_i[0] + r / 2
                y_min_i = obs_i[1] - r / 2
                y_max_i = obs_i[1] + r / 2
                
                x_min.append(x_min_i)
                x_max.append(x_max_i)
                y_min.append(y_min_i)
                y_max.append(y_max_i)
                
                obs = obs[((obs[:, 0] < x_min_i - r/ 2) | (obs[:, 0] > x_max_i + r / 2) | (obs[:, 1] < y_min_i - r/ 2) | (obs[:, 1] > y_max_i + r / 2))]
            
            x_min = np.array(x_min).round(2)
            x_max = np.array(x_max).round(2)
            y_min = np.array(y_min).round(2)
            y_max = np.array(y_max).round(2)
        else:
            x_min = np.copy(xm)
            x_max = np.copy(xM)
            y_min = np.copy(ym)
            y_max = np.copy(yM)
            obs = np.array(obs)
            for j in range(len(x_min)):
                
                obsxm = obs[:, 0] >= x_min[j] - r
                obsxM = obs[:, 0] <= x_max[j] + r
                obsym = obs[:, 1] >= y_min[j] - r
                obsyM = obs[:, 1] <= y_max[j] + r
                
                obsxm_s = jnp.abs(obs[:, 0] - x_min[j]) < 0.01
                obsxM_s = jnp.abs(x_max[j] - obs[:, 0]) < 0.01
                obsym_s = jnp.abs(obs[:, 1] - y_min[j]) < 0.01
                obsyM_s = jnp.abs(y_max[j] - obs[:, 1]) < 0.01
                
                obs_horizontal = x_max[j] - x_min[j] >= y_max[j] - y_min[j]
                obs_vertical = x_max[j] - x_min[j] <= y_max[j] - y_min[j]
                xmax_change_ind = np.where(obsxM & (obsym_s | obsyM_s)* obs_horizontal)[0] 
                xmin_change_ind = np.where(obsxm & (obsym_s | obsyM_s)* obs_horizontal)[0] 
                ymin_change_ind = np.where(obsym & (obsxm_s | obsxM_s)* obs_vertical)[0] 
                ymax_change_ind = np.where(obsyM & (obsxm_s | obsxM_s)* obs_vertical)[0] 
                
                if len(obs[xmin_change_ind, 0]) > 0:
                    x_min[j] = min(x_min[j], np.min(obs[xmin_change_ind, 0]))
                if len(obs[xmax_change_ind, 0]) > 0:
                    x_max[j] = max(x_max[j], np.max(obs[xmax_change_ind, 0]))
                if len(obs[ymin_change_ind, 1]) > 0:
                    y_min[j] = min(y_min[j], np.min(obs[ymin_change_ind, 1]))
                if len(obs[ymax_change_ind, 1]) > 0:
                    y_max[j] = max(y_max[j], np.max(obs[ymax_change_ind, 1]))
            
            obs_not_in_any_cluster = []
            
            
            for obs_i in obs:
                
                in_any_cluster = False
                for j in range(len(x_min)):
                    if (obs_i[0] >= x_min[j] - r) and (obs_i[0] <= x_max[j] + r) and (obs_i[1] >= y_min[j] - r) and (obs_i[1] <= y_max[j] + r):
                        in_any_cluster = True
                        break
                
                if not in_any_cluster:
                    obs_not_in_any_cluster.append(obs_i)
            
            x_min1, x_max1, y_min1, y_max1 = self.find_bounding_box(obs_not_in_any_cluster, r, [], [], [], [])
            x_min = np.concatenate([x_min, x_min1])
            x_max = np.concatenate([x_max, x_max1])
            y_min = np.concatenate([y_min, y_min1])
            y_max = np.concatenate([y_max, y_max1])

        return x_min, x_max, y_min, y_max

    def create_assistant_prompt_fn(self,leader_id, dir, graph, n_agent):
        """
        Create the assistant prompt for the LLM model.
        Args:
            leader_id: the id of the leader
            dir: the direction of the leader
            graph: the graph to create the assistant prompt from
            n_agent: the number of agents in the graph
        Returns:
            output_message: the assistant prompt message
        """
        
        
        leader_i = leader_id
        leader_dir_i = dir
        
        lead_rs = leader_i
        str_output = ' {"Leader": ' + str(lead_rs.item() + 1) + ','    
        if graph is None:
            if jnp.linalg.norm(leader_dir_i - jnp.array([1, 0])) < 0.1:
                str_output += '"Direction": "To right"'
            elif jnp.linalg.norm(leader_dir_i - jnp.array([-1, 0])) < 0.1:
                str_output += '"Direction": "To left"'
            else:
                str_output += '"Direction": "To goal"'
        else:
            actual_goal = graph.xg[leader_id]
            state_leader = graph.type_states(0, n_agent)
            state_leader = state_leader[leader_id]
            temp_goal = graph.type_states(1, n_agent)
            temp_goal = temp_goal[leader_id]
            if jnp.linalg.norm(temp_goal - actual_goal) < 0.1:
                str_output += '"Direction": "To goal"'
            else:
                dir = temp_goal - state_leader
                dir_ac = actual_goal - state_leader
                if jnp.cross(dir, dir_ac) > 0:
                    str_output += '"Direction": "To right"'
                else:
                    str_output += '"Direction": "To left"'
        str_output += '}'
        output_message = {"role": "assistant", "content": str_output}
        return output_message

    def create_assistant_prompt_waypoint_fn(self, leader_id, waypoint):
        """
        Create the assistant prompt for the LLM model.
        Args:
            leader_id: the id of the leader
            dir: the direction of the leader
            graph: the graph to create the assistant prompt from
            n_agent: the number of agents in the graph
        Returns:
            output_message: the assistant prompt message
        """
                
        waypoint = waypoint.reshape(-1, 2)

        str_output = '"Waypoints": ['
        for i in range(len(waypoint)):
            str_output += '[' + '{:.2f}'.format(waypoint[i, 0].item()) + ',' + '{:.2f}'.format(waypoint[i, 1].item()) + '],'
        str_output = str_output[:-1]
        str_output += ']'
        str_output += '}'
        output_message = {"role": "assistant", "content": str_output}
        return output_message

    def nominal_leader_dir_fn(self):
        """
        Return the nominal leader index and its nominal 2D direction vector.
        This function provides the nominal leader identifier and a default unit direction
        vector in the x-direction for the leader.
        Args:
            self: The instance of the containing class (not used).
        Returns:
            tuple: A pair (leader_idx, direction)
                - leader_idx (jnp.ndarray): scalar array containing the nominal leader index.
                - direction (jnp.ndarray): 1D array of length 2 representing the nominal direction [1, 0].
        """
        return jnp.array(0), jnp.array([1, 0])

    def LLM_leader_dir_fn(self, response, graph, n_agent):
        """
        Get the leader id and direction from the LLM response.
        Args:
            response: the response from the LLM model
            graph: the graph to get the leader id and direction from
            n_agent: the number of agents in the graph
        Returns:
            leader_id: the id of the leader
            LLM_direction: the direction of the leader
        Returns None, None if there is an error in the LLM response.
        """
        try:
            LLM_response = response
            LLM_response = LLM_response.replace('"', "'")
            LLM_response = LLM_response.replace('\n', '')
            LLM_response = LLM_response.replace('\n', '')
            LLM_response = LLM_response.replace(' ', '')
            LLM_response = LLM_response.replace('"', '')
            
            leader = [int(s) for s in LLM_response if s.isdigit()]
            len_leader = len(leader)
            leader_id = 0
            agent_states = graph.type_states(0, n_agent)
            for i in range(len_leader):
                leader_id += 10 ** (len_leader - i - 1) * leader[i]
            leader_id = int(leader_id) - 1
            if 'left' in LLM_response:
                LLM_direction = graph.xg[leader_id] - agent_states[leader_id]
                
                LLM_direction = jnp.array([-LLM_direction[1], LLM_direction[0]])
            elif 'right' in LLM_response:
                LLM_direction = graph.xg[leader_id] - agent_states[leader_id]
                
                LLM_direction = jnp.array([LLM_direction[1], -LLM_direction[0]])
            elif 'goal' in LLM_response:
                LLM_direction = graph.xg[leader_id] - agent_states[leader_id]
                
            else:
                LLM_direction = graph.xg[leader_id] - agent_states[leader_id]
                
            LLM_direction = LLM_direction / (jnp.linalg.norm(LLM_direction) + 1e-6)
        except:
            print('Error in LLM_leader_dir_fn')
            return None, None
        return jnp.array(leader_id), LLM_direction

    def barebone_message(self, LLM_response):
        """
        Sanitize a model response by normalizing quotes and removing newlines and spaces.
        Produces a compact single-line string suitable for lightweight parsing or comparison.
        Args:
            LLM_response (str): The raw response string returned by the LLM.
        Returns:
            str: The sanitized response with double quotes normalized, newlines removed, and spaces stripped.
        """
        LLM_response = LLM_response.replace('"', "'")
        LLM_response = LLM_response.replace('\n', '')
        LLM_response = LLM_response.replace('\n', '')
        LLM_response = LLM_response.replace(' ', '')
        LLM_response = LLM_response.replace('"', '')
        return LLM_response

    def find_median(self, messages, graph, n_agent):
        """
        Find the median message from the LLM responses.
        Args:
            messages: the messages from the LLM responses
            graph: the graph to get the leader id and direction from
            n_agent: the number of agents in the graph
        Returns:
            leader_id: the id of the leader from the most frequent message
            LLM_direction: the direction of the leader from the most frequent message
        """
        length = len(messages)
        mess_append = []
        leader_id = None
        LLM_direction = None
        for i in range(length):
            response = self.barebone_message(messages[i])
            mess_append.append(response)
        
        sim_count = jnp.zeros((length, 1))
        for i in range(length):
            sim_count = sim_count.at[i].set(mess_append.count(mess_append[i]))
            if any(sim_count > length / 2):
                break
        sim_count_max = jnp.argmax(sim_count)
        median_message = mess_append[int(sim_count_max)] 

        leader_id, waypoints = self.LLM_leader_waypoint_fn(median_message, graph, n_agent)
        
        leader_id = leader_id.astype(jnp.int32)
        return jnp.array(leader_id), waypoints

    def get_leader_id_dir(self, graph: GraphsTuple):
        """
        Return the index and direction of the "leader" agent.
        Selects the agent whose current goal is farthest from its agent state (Euclidean distance).
        If all current goals equal the true goals, a sentinel leader_id of -1 is returned.
        Args:
            graph (GraphsTuple): Graph structure containing true goals at graph.xg and
                providing current goal and agent states via graph.type_states(type_idx=..., n_type=...).
        Returns:
            tuple: (leader_id, leader_dir)
                leader_id (int or jnp.ndarray): index of the selected leader, or -1 if no leader exists.
                leader_dir (array): vector from the selected agent state to its current goal (goal - agent_state).
        """
        true_goals = graph.xg
        cur_goals = graph.type_states(type_idx=1, n_type=true_goals.shape[0])
        agent_states = graph.type_states(type_idx=0, n_type=true_goals.shape[0])
        leader_id = jnp.argmax(jnp.linalg.norm(cur_goals - agent_states, axis=-1))
        leader_id = jnp.where(jnp.allclose(cur_goals, true_goals), jnp.array([-1]), leader_id)
        leader_dir = cur_goals[leader_id] - agent_states[leader_id]
        return leader_id, leader_dir
        
    def LLM_leader_waypoint_fn(self, response, graph, n_agent, use_normalized_data=False):
        """
        Parse an LLM response to extract a leader index and a sequence of 2D waypoints.
        This function attempts to load JSON from the response, normalize waypoints if requested,
        and return the leader (0-based) and waypoint coordinates as JAX-compatible arrays.
        Args:
            response (str): Raw text from an LLM expected to contain a JSON object (or array)
                with keys "Leader" (1-based index) and "Waypoints". The function will try to
                extract a {...} substring and remove backslashes before parsing.
            graph: Object that provides type_states(start, n_agent) used when use_normalized_data
                is True. type_states(... ) should return an array-like where the first two
                columns are x,y agent states (used to compute the mean offset).
            n_agent (int): Number of agents passed to graph.type_states(...) when computing
                the mean state for denormalization.
            use_normalized_data (bool): If True, waypoints are treated as offsets and are
                shifted by the mean of agent positions (computed from graph). If False, no shift.
        Notes on Waypoints format:
            - If "Waypoints" is a list, each element is expected to be a 2-element sequence [x, y].
            - If "Waypoints" is not a list, the code expects an iterable of dict-like items
              with keys 'x' and 'y'.
            - The JSON "Leader" value is treated as 1-based and converted to 0-based by subtracting 1.
        Returns:
            tuple: (leader_id, waypoints)
                - leader_id: jnp.array scalar containing the 0-based leader index, or None if parsing fails.
                - waypoints: array-like of shape (k, 2) (JAX arrays or list of JAX arrays) giving
                  absolute waypoint coordinates, or None if parsing fails.
        """

        if len(response) == 0:
            return None, None
        try:
            if '{' in response and '}' in response:
                response = response[response.index('{'):response.index('}')+1]
            json_msg = json.loads(response.replace("\\", ''))
            if type(json_msg) == list:
                json_msg = json_msg[0]
        
            leader_id = json_msg['Leader'] - 1
            waypoints = json_msg['Waypoints']
            waypoints_ = []
            
            if use_normalized_data:
                states = graph.type_states(0, n_agent)
                states = states[:, :2]
                mean_states = jnp.mean(states, axis=0)
            else:
                mean_states = jnp.array([0.0, 0.0])
            
            if not isinstance(waypoints, list):
                for waypoint in waypoints:
                    x = waypoint['x'] + mean_states[0]
                    y = waypoint['y'] + mean_states[1]
                    waypoints_.append(jnp.array([x, y]))
            else:
                waypoints_ = jnp.zeros((len(waypoints), 2))
                i = 0   
                for waypoint in waypoints:
                    x = waypoint[0] + mean_states[0]
                    y = waypoint[1] + mean_states[1]
                    waypoints_ = waypoints_.at[i].set(jnp.array([x, y]))
                    i += 1
            return jnp.array(leader_id), waypoints_
        except:
            return None, None

    def leader_graph(self, graph, jit_policy, jit_leader_follower_assign, kk, leader_control, policy,prompt,all_prompts,reset_graph, leader_assign_count, t_mode, prompt_time_gap, num_LLM_calls, sent_token_count, received_token_count, prev_leader = -1,unsafe_mask_jit=None, envstate_jit=None, getgraph_jit=None,jit_mulit_leader_follower_assign=None):        
        """
        Assign the leader to the agents in the graph.
        Args:
            graph: the graph to assign the leader to
            num_agents: the number of agents in the graph
            jit_policy: the control policy function
            keep_mode: the number of steps to keep the leader
            jit_leader_follower_assign: the leader follower assignment function
            leader_model: the leader model to be used
            kk: the current iteration number
            log_dir: the log directory
            num_runtime_incontext_prompts: the number of runtime in-context prompts
            leader_control: the leader control function
            policy: the policy to be used for the leader control
            prompt: the prompt to be used for the LLM model
            all_prompts: all the prompts for bookkeeping
            LLM_calls: the number of LLM calls
            reset_graph: the function to reset the graph
            leader_assign_count: the number of leader assignments
            t_mode: the mode of the graph
            prompt_time_gap: the time gap between prompts
            num_LLM_calls: the number of LLM calls
            sent_token_count: the number of tokens sent to the LLM model
            received_token_count: the number of tokens received from the LLM model
        Returns:
            graph: the graph with the leader assigned
            num_LLM_calls: the number of LLM calls
            prompt: the prompt to be used for the LLM model
            all_prompts: all the prompts for bookkeeping
            leader_assign_count: the number of leader assignments
            t_mode: the mode of the graph
            prompt_time_gap: the time gap between prompts
            sent_token_count: the number of tokens sent to the LLM model
            received_token_count: the number of tokens received from the LLM model
        """
        new_obs = []
        num_agents = self.num_agents
        leader_model = self.leader_model
        use_local_leader = self.use_local_leader
        use_normalized_data = self.use_normalized_data
        keep_mode = self.keep_mode
            
        log_dir = self.log_dir
        num_runtime_incontext_prompts = self.num_runtime_incontext_prompts
        LLM_calls = self.LLM_calls
        all_obs = self.all_obs        
        num_waypoints = self.num_waypoints
        use_cot = self.use_cot
        
        leader_id = self.leaders

        agent_states = graph.type_states(0, num_agents)
        goals = graph.type_states(1, num_agents)
        if not type(self.waypoints) == int :
            waypoints = self.waypoints.reshape(-1, 2)
        else:
            waypoints = jnp.array([])
            
        if waypoints.shape[0] > 0 and self.main_leader > -1:
            leader_id = self.main_leader
            lead_waypoint_dist = jnp.linalg.norm(waypoints[0] - agent_states[leader_id])
            if lead_waypoint_dist < 0.1:
                if waypoints.shape[0] == 1:
                    waypoints = jnp.array([])
                else:
                    waypoints = waypoints[1:].reshape(-1,2)
                    waypoints = jnp.concatenate([waypoints, goals[leader_id].reshape(1, 2)], axis=0)

        self.all_graphs.append(graph)
        self.iter = kk
        actions = jit_policy(graph)
        action_norm = jnp.linalg.norm(actions, axis=-1)
        avg_speed = jnp.mean(action_norm)
        
        low_speed = avg_speed < 0.2
        far_from_goal = jnp.linalg.norm(graph.xg - agent_states[:, :2], axis=-1).mean() > 0.5

        c_ = jnp.linspace(0, 1, 20)
        c_ = c_[..., None, None]
        points = (1 - c_) * agent_states[None,...] + c_ * graph.xg[None,...]
        
        currect_connectivity = graph.connectivity
        current_goals = graph.xg
        current_obs = graph.env_states.obstacle
        env_state_fn = ft.partial(envstate_jit, obstacle=current_obs, goal=current_goals)

        env_states = jax.vmap(env_state_fn)(points)
        
        graphs_for_points_fn = ft.partial(getgraph_jit, adjacency=currect_connectivity, goals=current_goals)
        graphs_for_points = jax.vmap(graphs_for_points_fn)(env_states)

        
        unsafe_masks = unsafe_mask_jit(graphs_for_points)

        
        unsafe_mode = jnp.any(unsafe_masks, axis=0).any()
        
        use_leader_mode = low_speed & far_from_goal & unsafe_mode

        
        in_leader_mode = ~jnp.allclose(goals, graph.xg)

        leader_call_time = 0
        if (in_leader_mode and prompt_time_gap < keep_mode and len(waypoints) > 0):
            
            waypoints = waypoints.squeeze()        
            graph = jit_mulit_leader_follower_assign(graph, self.leaders, waypoints[0], waypoints, self.assignments, self.main_leader)
            
            prompt_time_gap += 1
        else:
            if use_leader_mode: 
                if num_agents > 10:
                    _, assignments = kmeans(agent_states, num_agents // 10 + 1)
                    if min(assignments) > 0:
                        assignments = assignments - min(assignments)
                    assert max(assignments) <= num_agents // 10
                    
                    num_agents_per_cluster = jnp.bincount(assignments)
                    if jnp.any(num_agents_per_cluster == 1):
                        
                        single_agent_in_clusters = jnp.where(num_agents_per_cluster == 1)[0]
                        agent_distances = jnp.linalg.norm(agent_states[:, None, :2] - agent_states[None, single_agent_in_clusters, :2], axis=-1)
                        j = 0
                        for ind in single_agent_in_clusters:
                            agent_distances = agent_distances.at[ind, j].set(100000)
                            j += 1
                        nearest_cluster = jnp.argmin(agent_distances, axis=0)
                        assignments = assignments.at[single_agent_in_clusters].set(assignments[nearest_cluster])
                    num_assignments = max(assignments) + 1
                    leaders = jnp.zeros((num_assignments,))
                    main_leader = -1
                    goal_dist = jnp.linalg.norm(goals[:, :2] - agent_states[:, :2], axis=-1)       
                    main_leader = jnp.argmin(goal_dist)
                    main_leader_cluster = assignments[main_leader]
                    agent_index_main = jnp.where(assignments == main_leader_cluster)[0]
                    for i in range(num_assignments):
                        if i == main_leader_cluster:
                            leaders = leaders.at[i].set(main_leader)
                            continue
                        else:
                            agent_index_i = jnp.where(assignments == i)[0]
                            if len(agent_index_i) == 0:
                                continue
                            agent_dist = jnp.linalg.norm(agent_states[None, agent_index_i, :2] - agent_states[agent_index_main, None, :2], axis=-1)
                            min_dist_id = jnp.argmin(agent_dist)
                            agent_i = min_dist_id % len(agent_index_i)
                            leader_id = agent_index_i[agent_i]
                            leaders = leaders.at[i].set(leader_id)
                    
                    leaders = leaders.astype(jnp.int32)
                    self.leaders = leaders
                    self.main_leader = main_leader
                    self.assignments = assignments
                else:
                    self.main_leader = -1
                    self.leaders = -1
                    self.assignments = jnp.zeros((num_agents,)).astype(jnp.int32)
                if leader_model == 'fixed':
                    print('Fixed leader for step: ', kk)
                    leader_id = 0
                    leader_dir = goals[leader_id] - agent_states[leader_id]
                    graph = jit_leader_follower_assign(graph, leader_id, leader_dir + agent_states[leader_id])
                    with open(f"{log_dir}/log_message.txt", "a") as f:
                        f.write('Fixed leader at step: ')
                        f.write(str(kk))
                        f.write('\n')
                    num_LLM_calls += 1
                    prompt_time_gap = 0
                elif leader_model == 'random':
                    print('Random leader for step: ', kk)
                    leader_id = np.random.randint(num_agents)
                    self.main_leader = leader_id
                    self.leaders = jnp.array([self.main_leader])
                    self.assignments = jnp.zeros((num_agents,)).astype(jnp.int32)
                    key_int = np.random.randint(0, 1000)
                    key = jax.random.PRNGKey(key_int)
                    waypoints = jax.random.uniform(key, (num_waypoints, 2), minval=-5, maxval=5) + agent_states[leader_id]
                    
                    graph = jit_mulit_leader_follower_assign(graph, self.leaders, waypoints[0], waypoints, self.assignments, self.main_leader)
                    with open(f"{log_dir}/log_message.txt", "a") as f:
                        f.write('Random leader at step: ')
                        f.write(str(kk))
                        f.write('\n')
                    num_LLM_calls += 1
                    prompt_time_gap = 0
                else:
                    agent_states_all, _, _, _, lidar_data = jax.vmap(jax.jit(self.get_info_single_graph))(tree_stack(self.all_graphs))
                    obs = lidar_data
                    obs_dist = jnp.linalg.norm(obs - agent_states_all[:, :, None, :], axis=-1)
                    obs_seen = obs_dist < 0.6
                    if len(all_obs) == 0:
                        all_obs = obs[obs_seen, :].round(2).tolist()
                        new_obs = obs[obs_seen, :].round(2)
                    else:
                        
                        all_obs = all_obs + obs[obs_seen, :].round(2).tolist()
                        new_obs = jnp.array(obs[obs_seen, :].tolist()).round(2)
                    
                    all_obs_np_scaled = jnp.unique((20 * jnp.array(all_obs)).round(0), axis=0)
                    if self.use_N_obs > -1:
                        all_obs_x = all_obs_np_scaled[-self.use_N_obs:, 0].tolist()
                        all_obs_y = all_obs_np_scaled[-self.use_N_obs:, 1].tolist()
                    else:
                        all_obs_x = all_obs_np_scaled[:, 0].tolist()
                        all_obs_y = all_obs_np_scaled[:, 1].tolist()
                    
                    new_obs = jnp.unique(new_obs, axis=0)

                    xm, xM, ym, yM = self.find_bounding_box(new_obs, 0.12, self.xm, self.xM, self.ym, self.yM)
                    xm1, xmind = jnp.unique(xm, return_index=True)
                    xM1, xMind = jnp.unique(xM, return_index=True)
                    ym1, ymind = jnp.unique(ym, return_index=True)
                    yM1, yMind = jnp.unique(yM, return_index=True)
                    ind_all = jnp.unique(jnp.concatenate((xmind, xMind, ymind, yMind)))
                    xm = xm[ind_all]
                    xM = xM[ind_all]
                    ym = ym[ind_all]
                    yM = yM[ind_all]

                    self.xm = xm
                    self.xM = xM
                    self.ym = ym
                    self.yM = yM
                    self.all_graphs = []
                    
                    if leader_assign_count < num_runtime_incontext_prompts or leader_model is None: 
                        print('Hand-designed leader for step: ', kk)
                        user_prompt, agent_indices = self.create_user_prompt_fn(graph, num_agents, kk, num_waypoints, use_normalized_data=use_normalized_data, use_local_leader=use_local_leader)

                        goal_dist = jnp.linalg.norm(goals[:, :2] - agent_states[:, :2], axis=-1)
                        leader_id = jnp.array([jnp.argmin(goal_dist)])
                        self.leaders = leader_id
                        self.main_leader = self.leaders
                        samples, sample_flag, leader_call_time = self.find_samples_astar(graph, num_agents, self.main_leader, [], all_obs_x, all_obs_y)
                        len_samples = len(samples)
                        samples = jnp.array(samples).round(2)
                        samples = samples[1:]
                        if len_samples > num_waypoints:
                            samples = samples[::len_samples // num_waypoints]

                        if len(samples) < num_waypoints:
                            samples = jnp.concatenate((samples, graph.xg[leader_id][None, :].repeat(num_waypoints - len(samples), axis=0).reshape(-1, 2)))
                        assistant_prompt = self.create_assistant_prompt_waypoint_fn(self.main_leader, samples)
                        waypoints = samples
                        
                        if self.incontext_file is not None and sample_flag == 1:
                            with open(self.incontext_file, "a") as f:
                                f.write(str(user_prompt))
                                f.write('\n')
                                f.write(str(assistant_prompt))
                                f.write('\n')
                        
                        leader_assign_count += 1
                        prompt.append(user_prompt)
                        prompt.append(assistant_prompt)
                        prompt_time_gap = 0
                        with open(f"{log_dir}/log_message.txt", "a") as f:
                            f.write('Hand-designed leader at step: ')
                            f.write(str(kk))
                            f.write('\n')
                            f.write(str(user_prompt))
                            f.write('\n')
                            f.write(str(assistant_prompt))
                            f.write('\n')
                        num_LLM_calls += 1
                    else:
                        
                        print('LLM for step: ', kk)
                        user_prompt, agent_indices = self.create_user_prompt_fn(graph, num_agents, kk, num_waypoints, use_normalized_data=use_normalized_data, use_local_leader=use_local_leader)
                        LLM_prompt = np.array(prompt).copy()
                        LLM_prompt = LLM_prompt.tolist()
                        LLM_prompt.append(user_prompt)
                        all_prompts.append(user_prompt)
                        if use_cot:
                            cot_prompt = {"role": "user", "content": 'Provide a step-by-step reasoning for the leader assignment and the waypoints for the leader in the presence of the given obstacles. Give a detailed description of how the leader will be assigned and the waypoints will be chosen. Check these steps for each of the agents and decide which agent can be the leader. Then, choose waypoints for the leader.'}
                            LLM_prompt.append(cot_prompt)
                            all_prompts.append(cot_prompt)
                        
                        
                        with open(f"{log_dir}/log_message.txt", "a") as f:
                            f.write('LLM queried at step: ')
                            f.write(str(kk))
                            f.write('\n')
                            f.write(str(user_prompt))
                            f.write('\n')
                        if len(agent_indices) == 0:
                            print('No agents to assign leader')
                        else:
                            if use_cot:
                                mess_rep, response = self.get_response(LLM_prompt, leader_model, LLM_calls,json_output=False)
                                sent_token_count += response['prompt_token_count']
                                received_token_count += response['generation_token_count']
                                new_message = {'role': 'assistant', 'content': mess_rep}
                                LLM_prompt.append(new_message)
                                all_prompts.append(new_message)
                                new_user_message = {'role': 'user', 'content': 'Based on the reasoning above, please provide the leader id and the waypoints for the leader in the JSON format.'}
                                LLM_prompt.append(new_user_message)
                                all_prompts.append(new_user_message)
                                mess_rep, response = self.get_response(LLM_prompt, leader_model, LLM_calls,json_output=True)
                                print(mess_rep)
                            else:
                                waypoints, in_tokens, out_tokens, leader_call_time = self.get_response(LLM_prompt, leader_model, LLM_calls,json_output=True, graph=graph, all_obs=all_obs)
                                sent_token_count += in_tokens
                                received_token_count += out_tokens
                            num_LLM_calls += 1
                        assistant_prompt = self.create_assistant_prompt_waypoint_fn(self.main_leader, waypoints)
                    
                    waypoints = waypoints.squeeze()     
                    if type(self.leaders) == int:
                        if self.leaders == -1:
                            self.leaders = jnp.array([self.main_leader])
                    elif len(self.leaders) == 0 or (self.leaders==-1).all():
                        self.leaders = jnp.array([self.main_leader])
                    graph = jit_mulit_leader_follower_assign(graph, self.leaders, waypoints[0], waypoints, self.assignments, self.main_leader)
                    
                    
                    all_prompts.append(assistant_prompt)
                    prompt_time_gap = 0
                                
            else:
                
                if in_leader_mode:
                    
                    graph = reset_graph(graph, waypoints)
    
        self.all_obs = all_obs
            
        self.waypoints = waypoints
        return graph, num_LLM_calls, prompt, all_prompts, leader_assign_count, t_mode, prompt_time_gap, sent_token_count, received_token_count, leader_id, leader_call_time
    