"""
多人对话 TTS 工具 v12.5
- 试听片段上下文前后各5句（共11句）
- 应用修改 & 重新生成全部（单次API调用，100%音色一致）
- 试听和重新生成都使用原项目同一API账号 + 同一参数
- 双风格预设：自然版（0.8）/ 朗读版（0.7）
- QQ邮箱监控通知
"""

import gradio as gr
import aiohttp
import asyncio
import os
import tempfile
import wave
import re
import base64
import time
import json
import shutil
import io
import threading
from datetime import datetime
from huggingface_hub import HfApi, hf_hub_download, list_repo_files, upload_file

# 导入监控模块
try:
    from monitor import stats, init_monitor
    MONITOR_ENABLED = True
except ImportError:
    MONITOR_ENABLED = False
    print("⚠️ 监控模块未找到，跳过监控功能")

# ============== 配置区域 ==============
MODEL = "gemini-2.5-pro-preview-tts"

# ============== 双 Vertex AI 配置（轮询模式） ==============
VERTEX_LOCATION = "us-central1"

# 存储多个 Vertex AI 账号信息
_vertex_accounts = []  # [{project_id, credentials, name}]
_vertex_next_idx = 0   # 轮询计数器：下一个任务从哪个账号开始
_vertex_idx_lock = threading.Lock()

def init_vertex_ai():
    """初始化所有 Vertex AI 账号"""
    global _vertex_accounts

    from google.oauth2 import service_account as sa_module
    from google.auth.transport.requests import Request

    # 按优先级读取环境变量：GCP_SA_JSON_1（新账号优先）、GCP_SA_JSON_2（旧账号兜底）
    env_keys = [
        ("GCP_SA_JSON_1", "账号1-新"),
        ("GCP_SA_JSON_2", "账号2-旧"),
        ("GCP_SERVICE_ACCOUNT_JSON", "默认账号"),  # 兼容旧配置
    ]

    seen_projects = set()

    for env_name, label in env_keys:
        sa_json = os.environ.get(env_name, "").strip()
        if not sa_json:
            continue

        try:
            sa_info = json.loads(sa_json)
            project_id = sa_info.get("project_id", "")

            # 避免重复添加同一个项目
            if project_id in seen_projects:
                continue
            seen_projects.add(project_id)

            creds = sa_module.Credentials.from_service_account_info(
                sa_info,
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            creds.refresh(Request())

            _vertex_accounts.append({
                "project_id": project_id,
                "credentials": creds,
                "name": f"{label}({project_id[:20]}...)",
            })
            print(f"✅ Vertex AI {label} 已启用！项目: {project_id}")
        except Exception as e:
            print(f"❌ Vertex AI {label} 初始化失败: {e}")

    if not _vertex_accounts:
        print("⚠️ 未配置任何 Vertex AI 账号！请设置 GCP_SA_JSON_1 和 GCP_SA_JSON_2 环境变量")
    else:
        print(f"🔄 Vertex AI 双账号轮询已就绪: {len(_vertex_accounts)} 个账号")

    return len(_vertex_accounts) > 0

def get_vertex_token(account_idx=0):
    """获取指定账号的有效访问令牌（自动刷新过期 token）"""
    from google.auth.transport.requests import Request
    creds = _vertex_accounts[account_idx]["credentials"]
    if creds.expired or not creds.token:
        creds.refresh(Request())
    return creds.token

init_vertex_ai()

# ============== 全局任务队列（严格串行，支持取消） ==============
class TaskQueue:
    """确保同一时间只有一个 API 请求在执行，其他自动排队等待。支持任务追踪和取消。"""

    def __init__(self):
        self._semaphore = None
        self._lock = threading.Lock()
        self._tasks = []              # [{id, name, folder, project, status, cancel_event, created, start_time}]
        self._recent_durations = []
        self._task_counter = 0

    def _ensure_semaphore(self):
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(1)

    @property
    def waiting_count(self):
        with self._lock:
            return sum(1 for t in self._tasks if t['status'] == 'waiting')

    @property
    def is_busy(self):
        with self._lock:
            return any(t['status'] == 'running' for t in self._tasks)

    def _avg_duration(self):
        if not self._recent_durations:
            return 90
        return sum(self._recent_durations) / len(self._recent_durations)

    def _format_time(self, seconds):
        m, s = divmod(int(seconds), 60)
        return f"{m}分{s}秒" if m > 0 else f"{s}秒"

    def register_task(self, name="任务", folder="", project=""):
        """注册新任务，返回 task_id。自动分配 Vertex AI 账号。"""
        with self._lock:
            self._task_counter += 1
            task_id = self._task_counter

            # 按任务轮询分配账号
            num_accounts = len(_vertex_accounts) if _vertex_accounts else 1
            global _vertex_next_idx
            with _vertex_idx_lock:
                acct_idx = _vertex_next_idx
                _vertex_next_idx = (acct_idx + 1) % num_accounts

            task = {
                'id': task_id,
                'name': name,
                'folder': folder,
                'project': project,
                'status': 'waiting',
                'cancel_event': asyncio.Event(),
                'created': time.time(),
                'start_time': None,
                'account_idx': acct_idx
            }
            self._tasks.append(task)
            position = sum(1 for t in self._tasks if t['status'] in ('waiting', 'running')) - 1
            acct_name = _vertex_accounts[acct_idx]['name'] if _vertex_accounts else "无"
            print(f"  📋 [#{task_id} {name}] 已注册，分配账号#{acct_idx+1}({acct_name})，前面 {position} 个任务")
            return task_id

    def cancel_task(self, task_id):
        """取消指定任务"""
        with self._lock:
            for task in self._tasks:
                if task['id'] == task_id:
                    old_status = task['status']
                    task['status'] = 'cancelled'
                    task['cancel_event'].set()
                    print(f"  ❌ [#{task_id} {task['name']}] 已取消（原状态: {old_status}）")
                    return True, task['name'], old_status
        return False, "", ""

    def cancel_all_waiting(self):
        """取消所有等待中的任务"""
        cancelled = 0
        with self._lock:
            for task in self._tasks:
                if task['status'] == 'waiting':
                    task['status'] = 'cancelled'
                    task['cancel_event'].set()
                    cancelled += 1
        if cancelled > 0:
            print(f"  ❌ 批量取消 {cancelled} 个等待任务")
        return cancelled

    def get_task_list(self):
        """获取当前所有活跃任务列表（排队中和执行中的）"""
        with self._lock:
            result = []
            for t in self._tasks:
                if t['status'] in ('waiting', 'running'):
                    info = {
                        'id': t['id'],
                        'name': t['name'],
                        'folder': t['folder'],
                        'project': t['project'],
                        'status': t['status'],
                        'created': t['created'],
                        'start_time': t['start_time'],
                        'elapsed': time.time() - t['start_time'] if t['start_time'] else 0
                    }
                    result.append(info)
            return result

    def get_queue_html(self):
        """生成任务队列的 HTML 显示"""
        tasks = self.get_task_list()
        if not tasks:
            return '<div style="text-align:center; color:#888; padding:20px;">✅ 当前无任务</div>'

        html = '<div style="display:grid; gap:8px;">'
        for t in tasks:
            if t['status'] == 'running':
                badge = '<span style="background:#4CAF50; color:#fff; padding:2px 8px; border-radius:4px; font-size:12px;">▶ 执行中</span>'
                elapsed = self._format_time(t['elapsed'])
                time_info = f'已用时 {elapsed}'
                bg = '#1a3a1a'
                border = '#4CAF50'
            else:
                badge = '<span style="background:#FF9800; color:#fff; padding:2px 8px; border-radius:4px; font-size:12px;">⏳ 等待中</span>'
                wait = self._format_time(time.time() - t['created'])
                time_info = f'已等 {wait}'
                bg = '#3a3a1a'
                border = '#FF9800'

            folder_info = f" | 📁 {t['folder']}" if t['folder'] else ""
            project_info = f" | 📄 {t['project']}" if t['project'] else ""

            # 转义名称防止 JS/HTML 注入
            safe_name = t['name'].replace("'", "\\'").replace('"', '&quot;')

            html += f'''
            <div style="background:{bg}; border:1px solid {border}; border-radius:8px; padding:10px 14px; display:flex; justify-content:space-between; align-items:center;">
                <div>
                    {badge}
                    <span style="color:#fff; margin-left:8px; font-size:14px;">#{t['id']} {t['name']}{folder_info}{project_info}</span>
                    <span style="color:#aaa; margin-left:8px; font-size:12px;">{time_info}</span>
                </div>
                <div style="cursor:pointer; padding:4px 12px; background:#c0392b; color:#fff; border-radius:6px; font-size:12px;"
                     onclick="if(confirm('确认取消任务 #{t['id']} {safe_name}？')){{ document.querySelector('#cancel_task_input textarea').value='{t['id']}'; document.querySelector('#cancel_task_input textarea').dispatchEvent(new Event('input', {{ bubbles: true }})); }}">
                    ✕ 取消
                </div>
            </div>'''
        html += '</div>'
        return html

    def queue_info_for_new_task(self):
        """新任务进来时，返回 (排队位置, 提示文本)"""
        with self._lock:
            position = sum(1 for t in self._tasks if t['status'] in ('waiting', 'running'))
            if position == 0:
                return 0, "✅ 无需排队，立即开始生成"
            est = self._format_time(position * self._avg_duration())
            return position, f"📋 排队中... 前面有 {position} 个任务 | 预计等待: ~{est}"

    async def acquire(self, task_id):
        """排队等待，获取执行权。支持取消检测。"""
        self._ensure_semaphore()

        task = None
        with self._lock:
            for t in self._tasks:
                if t['id'] == task_id:
                    task = t
                    break
        if not task:
            raise Exception("任务未注册")

        # 轮询：等待信号量，同时检查取消
        while True:
            if task['cancel_event'].is_set():
                with self._lock:
                    self._tasks = [t for t in self._tasks if t['id'] != task_id]
                raise asyncio.CancelledError("任务已取消")
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=1.0)
                break
            except asyncio.TimeoutError:
                continue

        # 获取到锁后再次检查取消
        if task['cancel_event'].is_set():
            self._semaphore.release()
            with self._lock:
                self._tasks = [t for t in self._tasks if t['id'] != task_id]
            raise asyncio.CancelledError("任务已取消")

        with self._lock:
            task['status'] = 'running'
            task['start_time'] = time.time()
        print(f"  🚀 [#{task_id} {task['name']}] 开始执行")

    def is_cancelled(self, task_id):
        """检查任务是否已被取消"""
        with self._lock:
            for t in self._tasks:
                if t['id'] == task_id:
                    return t['cancel_event'].is_set()
        return True

    def get_account_idx(self, task_id):
        """获取任务分配的账号索引"""
        with self._lock:
            for t in self._tasks:
                if t['id'] == task_id:
                    return t['account_idx']
        return 0

    def release(self, task_id):
        """任务完成，释放执行权"""
        with self._lock:
            duration = 0
            name = ""
            for t in self._tasks:
                if t['id'] == task_id:
                    duration = time.time() - t['start_time'] if t['start_time'] else 0
                    name = t['name']
                    break
            self._tasks = [t for t in self._tasks if t['id'] != task_id]
            if duration > 0:
                self._recent_durations.append(duration)
                if len(self._recent_durations) > 10:
                    self._recent_durations.pop(0)
        self._semaphore.release()
        print(f"  ✅ [#{task_id} {name}] 完成，用时 {int(duration)}秒")

task_queue = TaskQueue()

# HuggingFace Dataset 配置
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "")  # 格式: "username/tts-projects"

DATA_DIR = "./data/tts-projects"
os.makedirs(DATA_DIR, exist_ok=True)

# ============== 元数据缓存（加速历史记录加载） ==============
_meta_cache = {}  # path -> {meta, mtime}

def get_cached_meta(meta_path):
    """带缓存的 meta.json 读取"""
    try:
        mtime = os.path.getmtime(meta_path)
        if meta_path in _meta_cache and _meta_cache[meta_path]['mtime'] == mtime:
            return _meta_cache[meta_path]['meta']
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        _meta_cache[meta_path] = {'meta': meta, 'mtime': mtime}
        return meta
    except:
        return None

def invalidate_cache(path=None):
    """清除缓存"""
    global _meta_cache
    if path:
        _meta_cache.pop(path, None)
    else:
        _meta_cache = {}

# ============== HuggingFace 云存储 ==============
def hf_upload_project(project_dir):
    """上传单个项目到 HuggingFace Dataset"""
    if not HF_TOKEN or not HF_DATASET_REPO:
        return False

    try:
        api = HfApi(token=HF_TOKEN)
        # 计算相对路径
        rel_path = os.path.relpath(project_dir, DATA_DIR)

        # 上传目录中的所有文件
        for filename in os.listdir(project_dir):
            local_path = os.path.join(project_dir, filename)
            if os.path.isfile(local_path):
                repo_path = f"data/{rel_path}/{filename}"
                api.upload_file(
                    path_or_fileobj=local_path,
                    path_in_repo=repo_path,
                    repo_id=HF_DATASET_REPO,
                    repo_type="dataset"
                )
        print(f"✅ 已上传项目: {rel_path}")
        return True
    except Exception as e:
        print(f"❌ 上传失败: {e}")
        return False

def hf_upload_project_background(project_dir):
    """后台线程上传，不阻塞用户"""
    thread = threading.Thread(target=hf_upload_project, args=(project_dir,), daemon=True)
    thread.start()

def hf_delete_project(project_rel_path):
    """从 HuggingFace Dataset 删除项目"""
    if not HF_TOKEN or not HF_DATASET_REPO:
        return False

    try:
        api = HfApi(token=HF_TOKEN)
        # 列出仓库中的所有文件
        files = list_repo_files(repo_id=HF_DATASET_REPO, repo_type="dataset", token=HF_TOKEN)
        # 删除匹配的文件
        prefix = f"data/{project_rel_path}/"
        for f in files:
            if f.startswith(prefix):
                api.delete_file(path_in_repo=f, repo_id=HF_DATASET_REPO, repo_type="dataset")
        print(f"✅ 已删除云端项目: {project_rel_path}")
        return True
    except Exception as e:
        print(f"❌ 删除失败: {e}")
        return False

def hf_download_all():
    """从 HuggingFace Dataset 下载所有数据"""
    if not HF_TOKEN or not HF_DATASET_REPO:
        print("⚠️ 未配置 HF_TOKEN 或 HF_DATASET_REPO，跳过云端同步")
        return False

    try:
        # 列出所有文件
        print(f"📡 连接到 {HF_DATASET_REPO}...")
        all_files = list_repo_files(repo_id=HF_DATASET_REPO, repo_type="dataset", token=HF_TOKEN)
        print(f"  仓库中共有 {len(all_files)} 个文件")

        # 过滤出数据文件
        data_files = [f for f in all_files if f.startswith("data/")]
        print(f"  其中数据文件 {len(data_files)} 个")

        if not data_files:
            # 显示所有文件帮助调试
            if all_files:
                print(f"  文件列表: {all_files[:10]}...")
            print("📭 云端无数据文件")
            return True

        print(f"📥 正在从云端下载 {len(data_files)} 个文件...")
        downloaded = 0
        for repo_path in data_files:
            try:
                # 下载文件
                local_path = hf_hub_download(
                    repo_id=HF_DATASET_REPO,
                    filename=repo_path,
                    repo_type="dataset",
                    token=HF_TOKEN,
                    local_dir="./temp_download",
                    force_download=True
                )
                # 移动到正确位置
                rel_path = repo_path[5:]  # 去掉 "data/" 前缀
                target_path = os.path.join(DATA_DIR, rel_path)
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                shutil.copy2(local_path, target_path)
                downloaded += 1
                print(f"  ✓ {rel_path}")
            except Exception as e:
                print(f"  ⚠️ 下载失败 {repo_path}: {e}")

        # 清理临时目录
        if os.path.exists("./temp_download"):
            shutil.rmtree("./temp_download")

        print(f"✅ 云端数据同步完成，共下载 {downloaded} 个文件")
        return True
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def hf_upload_all_local():
    """上传所有本地数据到云端（用于首次同步）"""
    if not HF_TOKEN or not HF_DATASET_REPO:
        return "⚠️ 未配置云存储"

    uploaded = 0
    try:
        # 遍历所有本地项目
        for root, dirs, files in os.walk(DATA_DIR):
            if "meta.json" in files:
                # 这是一个项目目录
                hf_upload_project(root)
                uploaded += 1
        return f"✅ 已上传 {uploaded} 个项目到云端"
    except Exception as e:
        return f"❌ 上传失败: {e}"

# 启动时下载云端数据
print("🔄 正在同步云端数据...")
hf_download_all()
# =====================================

VOICES = {
    "Orus - 温暖男声 (推荐Host)": "Orus",
    "Puck - 活泼男声 (年轻)": "Puck",
    "Charon - 沉稳男声 (成熟)": "Charon",
    "Fenrir - 低沉男声 (深沉)": "Fenrir",
    "Autonoe - 友好中性 (推荐Guest)": "Autonoe",
    "Kore - 柔和女声 (温柔)": "Kore",
    "Aoede - 温柔女声 (甜美)": "Aoede",
    "Leda - 优雅女声 (知性)": "Leda",
    "Zephyr - 明亮女声 (活力)": "Zephyr",
}

def parse_script(text):
    """解析脚本"""
    dialogs = []
    for line in text.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        match = re.match(r'^([^:]+):\s*(.+)$', line)
        if match:
            dialogs.append((match.group(1).strip(), match.group(2).strip()))
    return dialogs

def split_batches(dialogs, size):
    """将对话分批，size=0 表示不分批"""
    if size <= 0 or size >= len(dialogs):
        return [dialogs]  # 不分批，一次性生成
    return [dialogs[i:i+size] for i in range(0, len(dialogs), size)]

def build_voice_map(dialogs, v1, v2):
    """构建 speaker -> voice 映射（仅支持 2 个 speaker）"""
    speakers = list(dict.fromkeys([d[0] for d in dialogs]))
    voice_map = {}
    voice_choices = [v1, v2]

    for i, speaker in enumerate(speakers[:2]):
        voice_map[speaker] = VOICES.get(voice_choices[i], "Orus")

    # 多余的 speaker 映射到第二个声音
    for speaker in speakers[2:]:
        voice_map[speaker] = VOICES.get(v2, "Orus")

    return voice_map, speakers

# ============== 异步 API 调用（双 Vertex AI 轮询） ==============
async def _call_gemini_api(payload, retries=3, label="请求", timeout_seconds=None, account_start_idx=None):
    """通用 Gemini API 调用"""
    if not _vertex_accounts:
        raise Exception("❌ 未配置任何 Vertex AI 账号，无法生成")

    if timeout_seconds is None:
        text_len = len(str(payload.get("contents", "")))
        if text_len < 500:
            timeout_seconds = 60
        elif text_len < 2000:
            timeout_seconds = 120
        elif text_len < 5000:
            timeout_seconds = 300
        elif text_len < 10000:
            timeout_seconds = 600
        else:
            timeout_seconds = min(1800, (text_len // 1000) * 90 + 300)
        print(f"  [{label}] 📊 文本{text_len}字符, ⏱️ 超时{timeout_seconds}秒({timeout_seconds//60}分钟)")

    timeout = aiohttp.ClientTimeout(total=timeout_seconds)

    # 准备 Vertex AI payload
    vertex_payload = json.loads(json.dumps(payload))
    for content in vertex_payload.get("contents", []):
        if "role" not in content:
            content["role"] = "user"

    last_error = ""

    # ====== 轮询：按任务分配账号 ======
    num_accounts = len(_vertex_accounts)
    if account_start_idx is not None:
        start_idx = account_start_idx % num_accounts
        print(f"  [{label}] 🔄 使用任务指定账号#{start_idx+1}")
    else:
        global _vertex_next_idx
        with _vertex_idx_lock:
            start_idx = _vertex_next_idx
            _vertex_next_idx = (start_idx + 1) % num_accounts
        print(f"  [{label}] 🔄 本次从账号#{start_idx+1}开始（交替轮询）")

    for i in range(num_accounts):
        acct_idx = (start_idx + i) % num_accounts
        account = _vertex_accounts[acct_idx]
        project_id = account["project_id"]
        acct_name = account["name"]

        vertex_url = (
            f"https://{VERTEX_LOCATION}-aiplatform.googleapis.com/v1beta1/"
            f"projects/{project_id}/locations/{VERTEX_LOCATION}/"
            f"publishers/google/models/{MODEL}:generateContent"
        )

        print(f"  [{label}] 🌐 尝试 {acct_name}, ⏱️ {timeout_seconds}秒")
        should_try_next = False  # 是否应该切换到下一个账号

        for attempt in range(retries):
            if attempt > 0:
                wait = 30 * attempt
                print(f"  [{label}] 🔄 {acct_name} 第 {attempt+1}/{retries} 次重试，等待 {wait}秒...")
                await asyncio.sleep(wait)
            try:
                token = get_vertex_token(acct_idx)
                headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {token}"
                }
                print(f"  [{label}] 📤 {acct_name} 请求中...")
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.post(vertex_url, json=vertex_payload, headers=headers) as resp:
                        status = resp.status
                        if status == 200:
                            data = await resp.json()
                            print(f"  [{label}] ✅ {acct_name} 成功!")
                            if MONITOR_ENABLED:
                                stats.record_api_call(acct_name, success=True, task_name=label)
                            return base64.b64decode(data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
                        elif status == 429:
                            print(f"  [{label}] ⚡ {acct_name} 限流(429)，切换下一个账号")
                            last_error = f"{acct_name} 限流(429)"
                            if MONITOR_ENABLED:
                                stats.record_api_call(acct_name, success=False, error_msg="限流429", task_name=label)
                                stats.record_quota_exhausted(acct_name)
                            should_try_next = True
                            break  # 跳出重试循环，切到下一个账号
                        elif status == 400:
                            try:
                                err_data = await resp.json()
                                err_msg = err_data.get("error", {}).get("message", "")[:200]
                            except:
                                err_msg = (await resp.text())[:200]
                            print(f"  [{label}] ❌ {acct_name} 400: {err_msg}")
                            # 400 通常是请求内容问题，换账号也没用
                            raise Exception(f"请求无效 (400): {err_msg[:150]}")
                        elif status in (499, 500, 503):
                            print(f"  [{label}] ⚡ {acct_name} {status}，重试")
                            last_error = f"{acct_name} {status}错误"
                            continue
                        elif status == 403:
                            print(f"  [{label}] ⚡ {acct_name} 权限不足(403)，切换下一个账号")
                            last_error = f"{acct_name} 权限不足(403)"
                            should_try_next = True
                            break
                        else:
                            text_resp = await resp.text()
                            print(f"  [{label}] ⚡ {acct_name} {status}: {text_resp[:100]}")
                            last_error = f"{acct_name} {status}错误"
                            should_try_next = True
                            break
            except asyncio.TimeoutError:
                print(f"  [{label}] ⚡ {acct_name} 超时（{timeout_seconds}秒），重试")
                last_error = f"{acct_name} 超时"
                continue
            except Exception as e:
                if "请求无效" in str(e):
                    raise e
                print(f"  [{label}] ⚡ {acct_name} 异常: {str(e)[:100]}")
                last_error = str(e)
                should_try_next = True
                break
        else:
            # for 循环正常结束（retries 次全部用完）
            print(f"  [{label}] ⚠️ {acct_name} {retries}次重试全部失败")
            should_try_next = True

        if should_try_next and i < num_accounts - 1:
            print(f"  [{label}] 📌 切换到下一个账号...")
            continue

    if MONITOR_ENABLED:
        stats.record_api_call("所有账号", success=False, error_msg=last_error, task_name=label)
    raise Exception(f"所有 Vertex AI 账号均失败（{num_accounts}个账号，各{retries}轮）: {last_error}")

async def generate_single_voice(text, voice_name, style, temp, account_start_idx=None):
    """单人模式生成音频 - 用于试听单句"""
    parts = []
    if style.strip():
        parts.append(f"Style: {style}")
    parts.append(text)

    payload = {
        "contents": [{"parts": [{"text": "\n".join(parts)}]}],
        "generationConfig": {
            "temperature": temp,
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": voice_name
                    }
                }
            }
        }
    }

    return await _call_gemini_api(payload, retries=4, label="单句", account_start_idx=account_start_idx)

async def generate_batch(dialogs, speakers, voice_map, style, temp, context_dialogs=None, account_start_idx=None):
    """批量生成音频（恰好 2 个 speaker）"""
    dialog_speakers = list(dict.fromkeys([d[0] for d in dialogs]))

    # ====== 构建文本 ======
    parts = []
    if style.strip():
        parts.append(f"Style instructions:\n{style}\n")

    if context_dialogs:
        parts.append("(Continue with the SAME voice tone, speed, and energy as the previous lines)")
        parts.append("Previous context for reference (DO NOT read these, just match the style):")
        for speaker, content in context_dialogs[-3:]:
            parts.append(f"  [{speaker}: {content[:50]}...]")
        parts.append("\nNow generate speech for the following (maintain consistent style):\n")
    else:
        parts.append("Please generate speech for the following multi-speaker dialogue:\n")

    for speaker, content in dialogs:
        parts.append(f"{speaker}: {content}")

    text_content = "\n".join(parts)
    print(f"  📊 请求: {len(dialogs)} 句, {len(dialog_speakers)} 人, {len(text_content)} 字符")

    # 构建 2 个声音配置
    configs = []
    for speaker in dialog_speakers[:2]:
        voice_name = voice_map.get(speaker, "Orus")
        configs.append({
            "speaker": speaker,
            "voiceConfig": {
                "prebuiltVoiceConfig": {
                    "voiceName": voice_name
                }
            }
        })
    print(f"  🎤 {', '.join([f'{s}→{voice_map.get(s, 'Orus')}' for s in dialog_speakers[:2]])}")

    payload = {
        "contents": [{"parts": [{"text": text_content}]}],
        "generationConfig": {
            "temperature": temp,
            "responseModalities": ["AUDIO"],
            "speechConfig": {"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": configs}}
        }
    }

    return await _call_gemini_api(payload, retries=5, label=f"批量{len(dialogs)}句", account_start_idx=account_start_idx)

async def probe_api(dialogs, speakers, voice_map, style, temp, account_start_idx=None):
    """快速探测 API 是否可用：只发前2句，30秒超时

    成功返回 True，失败抛出异常
    """
    probe_dialogs = dialogs[:2]

    dialog_speakers = list(dict.fromkeys([d[0] for d in probe_dialogs]))
    parts = []
    if style.strip():
        parts.append(f"Style instructions:\n{style}\n")
    parts.append("Please generate speech for the following:\n")
    for speaker, content in probe_dialogs:
        parts.append(f"{speaker}: {content}")

    configs = []
    for speaker in dialog_speakers[:2]:
        voice_name = voice_map.get(speaker, "Orus")
        configs.append({
            "speaker": speaker,
            "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_name}}
        })

    # 如果只有1个speaker，用单人模式
    if len(configs) == 1:
        payload = {
            "contents": [{"parts": [{"text": "\n".join(parts)}]}],
            "generationConfig": {
                "temperature": temp,
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice_map.get(dialog_speakers[0], "Orus")}}
                }
            }
        }
    else:
        payload = {
            "contents": [{"parts": [{"text": "\n".join(parts)}]}],
            "generationConfig": {
                "temperature": temp,
                "responseModalities": ["AUDIO"],
                "speechConfig": {"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": configs}}
            }
        }

    await _call_gemini_api(payload, retries=1, label="探测", timeout_seconds=30, account_start_idx=account_start_idx)
    return True

def merge_wav_chunks(chunks, output_path):
    with wave.open(output_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        for chunk in chunks:
            try:
                with wave.open(io.BytesIO(chunk), 'rb') as rf:
                    wf.writeframes(rf.readframes(rf.getnframes()))
            except:
                wf.writeframes(chunk[44:])

def get_audio_duration(audio_path):
    with wave.open(audio_path, 'rb') as wf:
        return wf.getnframes() / wf.getframerate()

def format_duration(seconds):
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes}:{secs:05.2f}"

def clean_text(text):
    return re.sub(r'<break\s+time="[^"]+"\s*/>', '', text).strip()

# ============== 文件夹管理 ==============
def get_folder_list():
    """获取所有文件夹"""
    folders = ["（根目录）"]
    if os.path.exists(DATA_DIR):
        for name in sorted(os.listdir(DATA_DIR)):
            folder_path = os.path.join(DATA_DIR, name)
            if os.path.isdir(folder_path) and not name.startswith('.'):
                # 检查是否是文件夹（不是项目）- 文件夹内没有 meta.json
                meta_path = os.path.join(folder_path, "meta.json")
                if not os.path.exists(meta_path):
                    # 统计文件夹内的项目数 - 只统计包含 meta.json 的子目录
                    count = 0
                    for f in os.listdir(folder_path):
                        sub_path = os.path.join(folder_path, f)
                        if os.path.isdir(sub_path):
                            sub_meta = os.path.join(sub_path, "meta.json")
                            if os.path.exists(sub_meta):
                                count += 1
                    folders.append(f"📁 {name} ({count}个项目)")
    return folders

def get_folder_name_from_selection(folder_selection):
    """从文件夹选择中提取文件夹名称（去掉项目数）"""
    if not folder_selection or folder_selection == "（根目录）":
        return None
    # 从 "📁 刘飞 (1个项目)" 提取 "刘飞"
    match = re.match(r'^📁\s*(.+?)\s*\(\d+个项目\)$', folder_selection)
    if match:
        return match.group(1)
    return None

def find_folder_in_choices(folder_name, choices):
    """在 choices 列表中找到匹配的文件夹选项"""
    if not folder_name:
        return "（根目录）"
    for choice in choices:
        if f"📁 {folder_name} " in choice:
            return choice
    return "（根目录）"

def refresh_folder_dropdown(current_selection):
    """刷新文件夹下拉框，保持选中状态"""
    folder_name = get_folder_name_from_selection(current_selection)
    new_choices = get_folder_list()
    new_value = find_folder_in_choices(folder_name, new_choices)
    return gr.update(choices=new_choices, value=new_value)

def create_folder(folder_name):
    """创建文件夹"""
    if not folder_name or not folder_name.strip():
        return gr.update(choices=get_folder_list()), "❌ 请输入文件夹名称"

    name = folder_name.strip()
    # 清理非法字符
    name = re.sub(r'[<>:"/\\|?*]', '_', name)

    folder_path = os.path.join(DATA_DIR, name)
    if os.path.exists(folder_path):
        return gr.update(choices=get_folder_list()), f"⚠️ 文件夹 '{name}' 已存在"

    os.makedirs(folder_path)
    return gr.update(choices=get_folder_list(), value=f"📁 {name} (0个项目)"), f"✅ 已创建文件夹: {name}"

def delete_folder(folder_selection):
    """删除文件夹"""
    if not folder_selection or folder_selection == "（根目录）":
        return gr.update(choices=get_folder_list()), "❌ 请选择要删除的文件夹"

    folder_name = folder_selection.replace("📁 ", "").split(" (")[0]
    folder_path = os.path.join(DATA_DIR, folder_name)

    if os.path.exists(folder_path):
        # 删除云端文件夹下的所有项目
        hf_delete_project(folder_name)

        shutil.rmtree(folder_path)
        return gr.update(choices=get_folder_list(), value="（根目录）"), f"✅ 已删除文件夹: {folder_name}"
    return gr.update(choices=get_folder_list()), "❌ 文件夹不存在"

def get_folder_path(folder_selection):
    """获取文件夹路径"""
    if not folder_selection or folder_selection == "（根目录）":
        return DATA_DIR
    folder_name = folder_selection.replace("📁 ", "").split(" (")[0]
    return os.path.join(DATA_DIR, folder_name)

# ============== 项目管理 ==============
def get_projects_in_folder(folder_selection):
    """获取文件夹内的项目列表"""
    folder_path = get_folder_path(folder_selection)
    projects = []

    if os.path.exists(folder_path):
        for name in sorted(os.listdir(folder_path), reverse=True):
            project_dir = os.path.join(folder_path, name)
            meta_path = os.path.join(project_dir, "meta.json")
            if os.path.exists(meta_path):
                meta = get_cached_meta(meta_path)
                if meta:
                    duration = meta.get('total_duration', 0)
                    title = meta.get('title', name)
                    count = meta.get('dialog_count', 0)
                    created = meta.get('created', name)
                    voices = meta.get('voices', {})
                    projects.append({
                        'id': name,
                        'title': title,
                        'count': count,
                        'duration': duration,
                        'created': created,
                        'voices': voices,
                        'path': project_dir
                    })
    return projects

def generate_projects_html(folder_selection):
    """生成项目列表HTML"""
    projects = get_projects_in_folder(folder_selection)

    if not projects:
        return """
        <div style="text-align: center; padding: 60px 20px; color: #888;">
            <div style="font-size: 48px; margin-bottom: 20px;">📭</div>
            <div style="font-size: 18px;">此文件夹暂无项目</div>
            <div style="font-size: 14px; margin-top: 10px;">在「新建项目」标签页创建新的音频</div>
        </div>
        """

    html = '<div style="display: grid; gap: 12px; padding: 10px;">'

    for p in projects:
        duration_str = format_duration(p['duration'])
        # 格式化时间
        try:
            dt = datetime.strptime(p['created'], '%Y%m%d_%H%M%S')
            time_str = dt.strftime('%m/%d %H:%M')
        except:
            time_str = p['created'][:10]

        # 获取 voice 信息
        voices = p.get('voices', {})
        voice_tags = ""
        colors = ["#4A9EFF", "#FF6B9D", "#50C878"]
        for i, (speaker, voice) in enumerate(list(voices.items())[:3]):
            voice_short = voice.split(' - ')[0] if ' - ' in voice else voice
            color = colors[i] if i < len(colors) else "#888"
            voice_tags += f'<span style="background:{color}33; color:{color}; padding:2px 6px; border-radius:4px; font-size:11px; margin-right:4px;">{speaker}: {voice_short}</span>'

        html += f'''
        <div style="background: linear-gradient(135deg, #1e3a5f 0%, #2d4a6f 100%);
                    border-radius: 12px; padding: 16px;
                    border: 1px solid #3d5a80;
                    transition: transform 0.2s, box-shadow 0.2s;
                    cursor: pointer;"
             onmouseover="this.style.transform='translateY(-2px)'; this.style.boxShadow='0 4px 12px rgba(0,0,0,0.3)';"
             onmouseout="this.style.transform='translateY(0)'; this.style.boxShadow='none';"
             onclick="document.querySelector('#project_id_input textarea').value='{p['id']}'; document.querySelector('#project_id_input textarea').dispatchEvent(new Event('input', {{ bubbles: true }}));">
            <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                <div style="flex: 1;">
                    <div style="font-size: 16px; font-weight: 600; color: #fff; margin-bottom: 8px;">
                        🎵 {p['title']}
                    </div>
                    <div style="display: flex; gap: 16px; color: #aaa; font-size: 13px; margin-bottom: 8px;">
                        <span>📝 {p['count']}句</span>
                        <span>⏱️ {duration_str}</span>
                        <span>📅 {time_str}</span>
                    </div>
                    <div style="margin-top: 6px;">{voice_tags}</div>
                </div>
                <div style="color: #4a9eff; font-size: 20px;">▶</div>
            </div>
        </div>
        '''

    html += '</div>'
    return html

def refresh_folder_view(folder_selection):
    """刷新文件夹视图"""
    html = generate_projects_html(folder_selection)
    projects = get_projects_in_folder(folder_selection)
    choices = [f"{p['id']} | {p['title']}" for p in projects]
    return html, gr.update(choices=choices, value=choices[0] if choices else None)

def load_project_by_id(project_id, folder_selection):
    """通过ID加载项目"""
    if not project_id:
        return None, "", "请选择项目"

    # 清理ID
    if " | " in project_id:
        project_id = project_id.split(" | ")[0]
    project_id = project_id.strip()

    folder_path = get_folder_path(folder_selection)
    project_dir = os.path.join(folder_path, project_id)

    audio_path = os.path.join(project_dir, "output.wav")
    meta_path = os.path.join(project_dir, "meta.json")

    if not os.path.exists(meta_path):
        return None, "", f"❌ 项目不存在: {project_id}"

    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    # 格式化脚本显示 - 不同 speaker 用不同颜色
    dialogs = meta.get("dialogs", [])
    script_html = format_script_html(dialogs)

    return (
        audio_path if os.path.exists(audio_path) else None,
        script_html,
        f"✅ {meta.get('title', project_id)} | {meta.get('dialog_count', 0)}句 | {format_duration(meta.get('total_duration', 0))}"
    )

def format_script_html(dialogs):
    """将对话格式化为带颜色区分的HTML - 护眼配色版"""
    if not dialogs:
        return ""

    # 获取所有 speaker 并分配颜色 - 护眼浅色系
    speakers = list(dict.fromkeys([d[0] for d in dialogs]))
    colors = {
        # (文字颜色, 背景色, 图标, 边框色)
        0: ("#2E7D32", "#E8F5E9", "🔵", "#81C784"),  # Speaker 1: 浅绿色护眼
        1: ("#AD1457", "#FCE4EC", "🔴", "#F48FB1"),  # Speaker 2: 浅粉色护眼
        2: ("#5E35B1", "#EDE7F6", "🟢", "#B39DDB"),  # Speaker 3: 浅紫色护眼
    }

    html = '''
    <div style="font-family: 'Segoe UI', Arial, sans-serif; max-height: 975px; overflow-y: auto; padding: 10px;">
        <table style="width: 100%; border-collapse: separate; border-spacing: 0 12px;">
    '''

    prev_speaker = None
    for i, (speaker, content) in enumerate(dialogs):
        speaker_idx = speakers.index(speaker) if speaker in speakers else 0
        text_color, bg_color, icon, border_color = colors.get(speaker_idx, ("#333", "#F5F5F5", "⚪", "#CCC"))

        # 清理 break 标签用于显示
        clean_content = re.sub(r'<break\s+time="[^"]+"\s*/>', ' ', content)

        # 如果 speaker 变化，添加分隔线
        separator = ""
        if prev_speaker is not None and prev_speaker != speaker:
            separator = f'''
            <tr>
                <td colspan="3" style="padding: 0;">
                    <div style="border-top: 2px dashed #DDD; margin: 10px 0;"></div>
                </td>
            </tr>
            '''
        prev_speaker = speaker

        html += f'''
        {separator}
        <tr style="background: {bg_color}; border-radius: 12px; box-shadow: 0 2px 4px rgba(0,0,0,0.08);">
            <td style="width: 55px; text-align: center; vertical-align: top; padding: 18px 10px;
                       border-left: 5px solid {border_color}; border-radius: 12px 0 0 12px;">
                <span style="color: #666; font-size: 20px; font-weight: bold;">{i+1}</span>
            </td>
            <td style="width: 140px; vertical-align: top; padding: 18px 12px;">
                <div style="color: {text_color}; font-weight: bold; font-size: 19px;">
                    {icon} {speaker}
                </div>
            </td>
            <td style="vertical-align: top; padding: 18px 20px 18px 12px; border-radius: 0 12px 12px 0;">
                <div style="color: #333; font-size: 21px; line-height: 1.9;">
                    {clean_content}
                </div>
            </td>
        </tr>
        '''

    html += '''
        </table>
    </div>
    '''
    return html

def delete_project(project_selection, folder_selection):
    """删除项目"""
    if not project_selection:
        return generate_projects_html(folder_selection), gr.update(), "请选择项目"

    project_id = project_selection.split(" | ")[0] if " | " in project_selection else project_selection
    folder_path = get_folder_path(folder_selection)
    project_dir = os.path.join(folder_path, project_id)

    if os.path.exists(project_dir):
        # 计算相对路径并删除云端数据
        rel_path = os.path.relpath(project_dir, DATA_DIR)
        hf_delete_project(rel_path)

        shutil.rmtree(project_dir)
        invalidate_cache()
        html = generate_projects_html(folder_selection)
        projects = get_projects_in_folder(folder_selection)
        choices = [f"{p['id']} | {p['title']}" for p in projects]
        return html, gr.update(choices=choices, value=None), "✅ 已删除"
    return generate_projects_html(folder_selection), gr.update(), "项目不存在"

# ============== 主生成函数（队列串行版，支持取消） ==============
async def generate_audio(folder_selection, project_title, script, style, v1, v2, temp, progress=gr.Progress()):
    """生成音频 - 严格串行，自动排队，支持取消"""
    if not script.strip():
        yield None, "❌ 请输入脚本", gr.update(), gr.update(), task_queue.get_queue_html()
        return

    task_id = None
    try:
        dialogs = parse_script(script)
        if not dialogs:
            yield None, "❌ 脚本格式错误\n正确格式：Speaker: Content", gr.update(), gr.update(), task_queue.get_queue_html()
            return

        voice_map, speakers = build_voice_map(dialogs, v1, v2)

        unique_speakers = list(dict.fromkeys([d[0] for d in dialogs]))
        if len(unique_speakers) != 2:
            names = ", ".join(unique_speakers)
            yield None, f"❌ 脚本必须包含恰好 2 个 Speaker！\n\n当前检测到 {len(unique_speakers)} 个: {names}\n\nGemini 多人 TTS 仅支持 2 个声音配置。\n请修改脚本后重试。", gr.update(), gr.update(), task_queue.get_queue_html()
            return

        # ====== 注册任务 ======
        folder_display = folder_selection if folder_selection != "（根目录）" else "根目录"
        task_name = project_title or f"{len(dialogs)}句对话"
        task_id = task_queue.register_task(name=task_name, folder=folder_display, project=project_title)

        position, queue_msg = task_queue.queue_info_for_new_task()

        msg = f"📁 保存到: {folder_display}\n"
        msg += f"🚀 一次性生成（{len(dialogs)} 句）\n"

        msg += "\n🎤 声音分配:\n"
        color_icons = ["🔵", "🔴"]
        for i, speaker in enumerate(speakers[:2]):
            voice_name = voice_map.get(speaker, "Orus")
            display_name = voice_name
            for name, code in VOICES.items():
                if code == voice_name:
                    display_name = name.split(' - ')[0]
                    break
            msg += f"   {color_icons[i]} {speaker} → {display_name}\n"

        if position > 0:
            msg += f"\n{queue_msg}\n"
        yield None, msg, gr.update(), gr.update(), task_queue.get_queue_html()

        # ====== 排队等待（支持取消） ======
        try:
            await task_queue.acquire(task_id)
        except asyncio.CancelledError:
            yield None, "⚠️ 任务已取消", gr.update(), gr.update(), task_queue.get_queue_html()
            return

        try:
            # 获取任务分配的账号
            acct_idx = task_queue.get_account_idx(task_id)
            acct_name = _vertex_accounts[acct_idx]['name'] if _vertex_accounts else "无"
            msg += f"\n▶️ 开始生成...（使用 {acct_name}）\n"
            yield None, msg, gr.update(), gr.update(), task_queue.get_queue_html()

            # 检查取消
            if task_queue.is_cancelled(task_id):
                yield None, "⚠️ 任务已取消", gr.update(), gr.update(), task_queue.get_queue_html()
                return

            # ====== 快速探测 API ======
            msg += "🔍 探测 API 连通性..."
            yield None, msg, gr.update(), gr.update(), task_queue.get_queue_html()

            try:
                await probe_api(dialogs, speakers, voice_map, style, temp, account_start_idx=acct_idx)
                msg += " ✅ API 正常\n"
                yield None, msg, gr.update(), gr.update(), task_queue.get_queue_html()
            except Exception as e:
                msg += f" ❌ API 不可用: {str(e)}\n"
                msg += "⚠️ 当前 API 无法连通，请稍后再试\n"
                yield None, msg, gr.update(), gr.update(), task_queue.get_queue_html()
                return

            # 检查取消
            if task_queue.is_cancelled(task_id):
                yield None, "⚠️ 任务已取消", gr.update(), gr.update(), task_queue.get_queue_html()
                return

            # 确定保存路径
            folder_path = get_folder_path(folder_selection)
            os.makedirs(folder_path, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            project_dir = os.path.join(folder_path, timestamp)
            os.makedirs(project_dir, exist_ok=True)

            # 一次性生成（确保整体风格一致）
            progress(0.5, desc="生成中...")
            msg += f"🔄 一次性生成（{len(dialogs)} 句）... 请耐心等待\n"
            yield None, msg, gr.update(), gr.update(), task_queue.get_queue_html()

            try:
                chunk = await generate_batch(dialogs, speakers, voice_map, style, temp, account_start_idx=acct_idx)
                msg += "✅ 生成成功\n"
            except Exception as e:
                msg += f"❌ {str(e)}\n"
                yield None, msg, gr.update(), gr.update(), task_queue.get_queue_html()
                return

            # 检查取消
            if task_queue.is_cancelled(task_id):
                if os.path.exists(project_dir):
                    shutil.rmtree(project_dir)
                yield None, "⚠️ 任务已取消", gr.update(), gr.update(), task_queue.get_queue_html()
                return

            # 合并输出
            msg += "\n🔄 合并音频..."
            output_audio = os.path.join(project_dir, "output.wav")
            merge_wav_chunks([chunk], output_audio)
            total_duration = get_audio_duration(output_audio)
            msg += f" ✅\n\n📁 总时长: {format_duration(total_duration)}"

            # 保存元数据
            voice_assignments = {speakers[i]: [v1, v2][i] for i in range(min(2, len(speakers)))}
            meta = {
                "title": project_title or timestamp,
                "created": timestamp,
                "script": script,
                "dialogs": dialogs,
                "dialog_count": len(dialogs),
                "voices": voice_assignments,
                "style": style,
                "temperature": temp,
                "batch_size": 0,
                "total_duration": total_duration,
                "folder": folder_selection,
                "account_idx": acct_idx
            }
            with open(os.path.join(project_dir, "meta.json"), 'w', encoding='utf-8') as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)

            # 清除缓存，使历史记录能看到新项目
            invalidate_cache()

            # 记录统计
            if MONITOR_ENABLED:
                stats.record_audio_complete(total_duration, len(dialogs))

            hf_upload_project_background(project_dir)

            remaining = task_queue.waiting_count
            if remaining > 0:
                msg += f"\n\n✅ 完成！\n📋 队列中还有 {remaining} 个任务等待"
            else:
                msg += "\n\n✅ 完成！"

            progress(1.0)
            yield output_audio, msg, refresh_folder_dropdown(folder_selection), generate_projects_html(folder_selection), task_queue.get_queue_html()

        finally:
            task_queue.release(task_id)
            task_id = None  # 防止外层 except 重复清理

    except asyncio.CancelledError:
        if MONITOR_ENABLED:
            stats.record_task_cancelled()
        yield None, "⚠️ 任务已取消", gr.update(), gr.update(), task_queue.get_queue_html()
    except Exception as e:
        yield None, f"❌ 失败: {str(e)}", gr.update(), gr.update(), task_queue.get_queue_html()

# ============== 局部修改 ==============

def get_edit_projects(folder_selection):
    """获取编辑用的项目列表"""
    projects = get_projects_in_folder(folder_selection)
    return [f"{p['id']} | {p['title']}" for p in projects]

def load_for_edit(project_selection, folder_selection):
    """加载项目用于编辑"""
    if not project_selection:
        return gr.update(choices=[]), "", "请选择项目"

    project_id = project_selection.split(" | ")[0]
    folder_path = get_folder_path(folder_selection)
    meta_path = os.path.join(folder_path, project_id, "meta.json")

    if not os.path.exists(meta_path):
        return gr.update(choices=[]), "", "项目不存在"

    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    dialogs = meta.get("dialogs", [])
    choices = [f"{i+1}. [{d[0]}] {clean_text(d[1])[:50]}..." for i, d in enumerate(dialogs)]

    return gr.update(choices=choices, value=choices[0] if choices else None), "", f"✅ 已加载「{meta.get('title', project_id)}」- {len(dialogs)} 句"

def get_sentence_text(project_selection, sentence_selection, folder_selection):
    """获取句子文本"""
    if not project_selection or not sentence_selection:
        return ""

    project_id = project_selection.split(" | ")[0]
    folder_path = get_folder_path(folder_selection)
    meta_path = os.path.join(folder_path, project_id, "meta.json")

    if not os.path.exists(meta_path):
        return ""

    try:
        idx = int(sentence_selection.split(".")[0]) - 1
    except:
        return ""

    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    dialogs = meta.get("dialogs", [])
    if idx < len(dialogs):
        return dialogs[idx][1]
    return ""

async def preview_single_sentence(project_selection, sentence_selection, new_text, folder_selection, style, v1, v2, temp):
    """试听片段（使用多人批量模式 + 上下文 + 原项目同一账号，保持音色一致）"""
    if not project_selection or not sentence_selection:
        return None, None, "❌ 请先选择项目和句子"

    project_id = project_selection.split(" | ")[0]
    folder_path = get_folder_path(folder_selection)
    project_dir = os.path.join(folder_path, project_id)
    meta_path = os.path.join(project_dir, "meta.json")

    if not os.path.exists(meta_path):
        return None, None, "❌ 项目不存在"

    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    dialogs = meta.get("dialogs", [])

    # 使用原项目的 style 和 temperature（确保一致性）
    original_style = meta.get("style", style)
    original_temp = meta.get("temperature", temp)
    # 使用原项目生成时的账号（确保同一个 API 账号）
    original_account_idx = meta.get("account_idx", None)

    try:
        idx = int(sentence_selection.split(".")[0]) - 1
    except:
        return None, None, "❌ 无效的句子选择"

    if idx >= len(dialogs):
        return None, None, "❌ 句子索引超出范围"

    # 构建上下文窗口（前2句 + 目标句 + 后2句）
    ctx_before = 5
    ctx_after = 5
    start = max(0, idx - ctx_before)
    end = min(len(dialogs), idx + ctx_after + 1)

    # 构建带修改的对话片段
    context_dialogs = []
    for i in range(start, end):
        speaker = dialogs[i][0]
        if i == idx and new_text.strip():
            content = new_text.strip()
        else:
            content = dialogs[i][1]
        context_dialogs.append([speaker, content])

    voice_map, speakers = build_voice_map(dialogs, v1, v2)

    # 确保片段中包含 2 个 speaker（Gemini 要求）
    segment_speakers = list(dict.fromkeys([d[0] for d in context_dialogs]))
    if len(segment_speakers) < 2:
        while start > 0 and len(segment_speakers) < 2:
            start -= 1
            sp = dialogs[start][0]
            context_dialogs.insert(0, [sp, dialogs[start][1]])
            if sp not in segment_speakers:
                segment_speakers.append(sp)
        while end < len(dialogs) and len(segment_speakers) < 2:
            sp = dialogs[end][0]
            context_dialogs.append([sp, dialogs[end][1]])
            if sp not in segment_speakers:
                segment_speakers.append(sp)
            end += 1

    # 确定使用的账号
    use_account = original_account_idx
    acct_label = ""
    if use_account is not None and use_account < len(_vertex_accounts):
        acct_label = f"使用原账号#{use_account+1}"
    else:
        use_account = None  # 回退到自动分配
        acct_label = "自动分配账号"

    if len(segment_speakers) < 2:
        # 单人模式
        speaker = dialogs[idx][0]
        content = new_text.strip() if new_text.strip() else dialogs[idx][1]
        voice_name = voice_map.get(speaker, "Orus")

        task_id = task_queue.register_task(name=f"试听第{idx+1}句", folder="", project="局部修改")
        try:
            await task_queue.acquire(task_id)
        except asyncio.CancelledError:
            return None, None, "⚠️ 任务已取消"
        try:
            forced_acct = use_account if use_account is not None else task_queue.get_account_idx(task_id)
            audio_data = await generate_single_voice(content, voice_name, original_style, original_temp, account_start_idx=forced_acct)
        except Exception as e:
            return None, None, f"❌ 生成失败: {str(e)}"
        finally:
            task_queue.release(task_id)
    else:
        # 多人批量模式（与整体生成一致）
        total = len(context_dialogs)

        task_id = task_queue.register_task(name=f"试听第{idx+1}句(含上下文{total}句)", folder="", project="局部修改")
        try:
            await task_queue.acquire(task_id)
        except asyncio.CancelledError:
            return None, None, "⚠️ 任务已取消"
        try:
            forced_acct = use_account if use_account is not None else task_queue.get_account_idx(task_id)
            audio_data = await generate_batch(context_dialogs, speakers, voice_map, original_style, original_temp, account_start_idx=forced_acct)
        except Exception as e:
            return None, None, f"❌ 生成失败: {str(e)}"
        finally:
            task_queue.release(task_id)

    # 保存试听音频
    preview_dir = os.path.join(project_dir, "previews")
    os.makedirs(preview_dir, exist_ok=True)

    target_content = new_text.strip() if new_text.strip() else dialogs[idx][1]
    safe_content = re.sub(r'[<>:"/\\|?*]', '', target_content[:30])
    filename = f"sentence_{idx+1}_{safe_content}.wav"
    preview_path = os.path.join(preview_dir, filename)

    merge_wav_chunks([audio_data], preview_path)
    duration = get_audio_duration(preview_path)

    ctx_info = f"(含{end-start}句上下文, {acct_label}, temp={original_temp})" if len(segment_speakers) >= 2 else f"(单人模式, {acct_label})"
    return preview_path, preview_path, f"✅ 第{idx+1}句 [{dialogs[idx][0]}] | 时长: {format_duration(duration)} {ctx_info}"

async def apply_edit_and_regenerate(project_selection, sentence_selection, new_text, folder_selection, style, v1, v2, temp, progress=gr.Progress()):
    """应用修改并重新生成整段音频（单次API调用，保证100%音色一致）"""
    if not project_selection or not sentence_selection:
        yield None, None, "❌ 请先选择项目和句子"
        return
    if not new_text.strip():
        yield None, None, "❌ 请输入新文本"
        return

    project_id = project_selection.split(" | ")[0]
    folder_path = get_folder_path(folder_selection)
    project_dir = os.path.join(folder_path, project_id)
    meta_path = os.path.join(project_dir, "meta.json")

    if not os.path.exists(meta_path):
        yield None, None, "❌ 项目不存在"
        return

    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)

    dialogs = meta.get("dialogs", [])

    try:
        idx = int(sentence_selection.split(".")[0]) - 1
    except:
        yield None, None, "❌ 无效的句子选择"
        return

    if idx >= len(dialogs):
        yield None, None, "❌ 句子索引超出范围"
        return

    # 使用原项目的 style、temperature、账号
    original_style = meta.get("style", style)
    original_temp = meta.get("temperature", temp)
    original_account_idx = meta.get("account_idx", None)

    # 修改目标句
    old_text = dialogs[idx][1]
    dialogs[idx][1] = new_text.strip()

    voice_map, speakers = build_voice_map(dialogs, v1, v2)

    task_name = f"重新生成({meta.get('title', project_id)})"
    task_id = task_queue.register_task(name=task_name, folder=folder_selection, project=meta.get('title', ''))

    msg = f"📝 修改第{idx+1}句:\n"
    msg += f"   旧: {old_text[:50]}...\n"
    msg += f"   新: {new_text.strip()[:50]}...\n"
    msg += f"🔄 使用原项目参数重新生成全部 {len(dialogs)} 句...\n"
    yield None, None, msg

    try:
        await task_queue.acquire(task_id)
    except asyncio.CancelledError:
        dialogs[idx][1] = old_text
        yield None, None, "⚠️ 任务已取消"
        return

    try:
        # 使用原项目的账号
        if original_account_idx is not None and original_account_idx < len(_vertex_accounts):
            acct_idx = original_account_idx
            acct_name = _vertex_accounts[acct_idx]['name']
            msg += f"🔑 使用原账号: {acct_name}\n"
        else:
            acct_idx = task_queue.get_account_idx(task_id)
            msg += f"🔑 自动分配账号\n"

        # 探测 API
        msg += "🔍 探测 API..."
        yield None, None, msg
        try:
            await probe_api(dialogs, speakers, voice_map, original_style, original_temp, account_start_idx=acct_idx)
            msg += " ✅\n"
        except Exception as e:
            dialogs[idx][1] = old_text
            msg += f" ❌ {str(e)}\n"
            yield None, None, msg
            return

        # 生成
        progress(0.5, desc="重新生成中...")
        msg += f"🔄 生成中（{len(dialogs)} 句, temp={original_temp}）... 请耐心等待\n"
        yield None, None, msg

        try:
            chunk = await generate_batch(dialogs, speakers, voice_map, original_style, original_temp, account_start_idx=acct_idx)
            msg += "✅ 生成成功\n"
        except Exception as e:
            dialogs[idx][1] = old_text
            msg += f"❌ 生成失败: {str(e)}\n（原文本已恢复）"
            yield None, None, msg
            return

        # 备份旧音频
        output_audio = os.path.join(project_dir, "output.wav")
        backup_audio = os.path.join(project_dir, "output_backup.wav")
        if os.path.exists(output_audio):
            shutil.copy2(output_audio, backup_audio)

        # 保存新音频
        merge_wav_chunks([chunk], output_audio)
        total_duration = get_audio_duration(output_audio)

        # 更新 meta.json
        meta["dialogs"] = dialogs
        meta["total_duration"] = total_duration
        meta["last_edited"] = datetime.now().strftime('%Y%m%d_%H%M%S')
        meta["edit_history"] = meta.get("edit_history", [])
        meta["edit_history"].append({
            "sentence": idx + 1,
            "old": old_text,
            "new": new_text.strip(),
            "time": datetime.now().strftime('%Y%m%d_%H%M%S')
        })

        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        invalidate_cache()

        if MONITOR_ENABLED:
            stats.record_audio_complete(total_duration, len(dialogs))

        progress(1.0)
        msg += f"\n📁 总时长: {format_duration(total_duration)}"
        msg += f"\n✅ 已保存！旧版本备份为 output_backup.wav"
        yield output_audio, output_audio, msg

    finally:
        task_queue.release(task_id)

def load_file(f):
    if not f:
        return ""
    try:
        with open(f, 'r', encoding='utf-8') as file:
            return file.read()
    except:
        return ""

# ============== UI ==============
with gr.Blocks(title="多人对话 TTS", theme=gr.themes.Soft()) as app:

    gr.Markdown(f"""# 🎙️ 多人对话 TTS 工具
### 模型: `{MODEL}`
""")

    with gr.Tabs():
        # ===== 新建项目 =====
        with gr.TabItem("📝 新建项目"):
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("### 📁 保存位置")
                    with gr.Row():
                        folder_select = gr.Dropdown(
                            label="选择文件夹",
                            choices=get_folder_list(),
                            value="（根目录）",
                            scale=2
                        )
                        new_folder_name = gr.Textbox(label="新建文件夹", placeholder="输入名称...", scale=2)
                        create_folder_btn = gr.Button("➕ 创建", scale=1)
                    folder_status = gr.Textbox(label="", lines=1, show_label=False, interactive=False)

                    gr.Markdown("### 📄 项目内容")
                    project_title = gr.Textbox(label="项目名称", placeholder="例：L7-开场白")
                    file_input = gr.File(label="上传脚本 (.txt)", file_types=[".txt"], type="filepath")
                    script_input = gr.Textbox(
                        label="脚本内容",
                        lines=12,
                        placeholder="""Speaker 1: Hello everyone! Welcome back to our English learning podcast.
Speaker 2: Hi! I'm excited too! Today's lesson is really fun.
Speaker 1: Yes! So let me tell you the story first.
Speaker 2: Oh, I remember my first day at work... I was so scared!

⚠️ 注意：Speaker 名称必须与右侧声音分配中的名称完全一致"""
                    )

                    # 风格预设
                    style_preset = gr.Dropdown(
                        label="🎭 风格预设",
                        choices=["🎙️ 自然版（推荐）", "📖 朗读版（更清晰）"],
                        value="🎙️ 自然版（推荐）"
                    )

                    style_input = gr.Textbox(
                        label="风格指令",
                        value="""Speak naturally and at a CONSISTENT moderate pace throughout.
Maintain the SAME energy level and tone from start to finish.
Be warm, friendly and encouraging, like a real podcast conversation.
Pronounce words clearly. Do not speed up or slow down as you progress.""",
                        lines=4
                    )

                    temp_slider = gr.Slider(
                        label="Temperature（较低值更稳定一致）",
                        minimum=0, maximum=2, value=0.8, step=0.1,
                        info="自然版建议0.8 | 朗读版建议0.7"
                    )

                with gr.Column(scale=2):
                    gr.Markdown("""### 🎤 声音分配
[🔊 试听声音 → Google AI Studio](https://aistudio.google.com/prompts/new_chat)

💡 Gemini 多人 TTS 仅支持 **2 个声音**，脚本必须包含恰好 2 个 Speaker
""")
                    v1 = gr.Dropdown(label="🔵 声音 1（Speaker 1）", choices=list(VOICES.keys()), value="Orus - 温暖男声 (推荐Host)")
                    v2 = gr.Dropdown(label="🔴 声音 2（Speaker 2）", choices=list(VOICES.keys()), value="Autonoe - 友好中性 (推荐Guest)")

                    gr.Markdown("""
💡 **脚本格式示例**:
```
Speaker 1: Hello everyone!
Speaker 2: Hi there!
```
*确保名称一致: "Speaker 1" 而不是 "speaker1" 或 "Speaker1"*
*⚠️ 必须恰好 2 个不同的 Speaker 名称*
""")

                    gen_btn = gr.Button("🎵 生成音频", variant="primary", size="lg")
                    audio_out = gr.Audio(label="🎵 生成结果")

            # ====== 任务队列面板 ======
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 📋 任务队列")
                    queue_html = gr.HTML(value=task_queue.get_queue_html(), elem_id="queue_display")
                    with gr.Row():
                        queue_refresh_btn = gr.Button("🔄 刷新队列", size="sm")
                        cancel_all_btn = gr.Button("🗑️ 取消所有等待", size="sm", variant="stop")
                    cancel_task_input = gr.Textbox(visible=False, elem_id="cancel_task_input")
                    cancel_status = gr.Textbox(label="", lines=1, show_label=False, interactive=False)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("### 📊 当前任务详情")
                    status_out = gr.Textbox(label="执行日志", lines=10)

        # ===== 历史记录 =====
        with gr.TabItem("📚 历史记录"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📁 文件夹")
                    history_folder = gr.Dropdown(
                        label="",
                        choices=get_folder_list(),
                        value="（根目录）",
                        show_label=False
                    )
                    with gr.Row():
                        history_refresh_btn = gr.Button("🔄 刷新", size="sm")
                        delete_folder_btn = gr.Button("🗑️ 删除文件夹", size="sm", variant="stop")
                    with gr.Row():
                        cloud_sync_btn = gr.Button("☁️ 同步到云端", size="sm", variant="secondary")
                    cloud_status = gr.Textbox(label="云端状态", lines=1, interactive=False)

                    gr.Markdown("---")
                    gr.Markdown("### 🎵 当前项目")
                    history_project_select = gr.Dropdown(label="", choices=[], show_label=False)
                    with gr.Row():
                        load_project_btn = gr.Button("▶️ 加载", variant="primary")
                        delete_project_btn = gr.Button("🗑️ 删除", variant="stop")
                    history_status = gr.Textbox(label="状态", lines=1)

                    history_audio = gr.Audio(label="🎵 音频预览")

                with gr.Column(scale=1):
                    gr.Markdown("### 📋 项目列表（点击加载）")
                    projects_html = gr.HTML(value=generate_projects_html("（根目录）"))
                    project_id_input = gr.Textbox(visible=False, elem_id="project_id_input")

                with gr.Column(scale=4):
                    gr.Markdown("### 📝 脚本内容（对照审核）")
                    gr.Markdown("*🔵 Speaker 1 (浅绿) | 🔴 Speaker 2 (浅粉)*")
                    history_script = gr.HTML(
                        value="<div style='text-align:center; color:#888; padding:60px; font-size:18px;'>← 选择项目后显示脚本</div>",
                    )

        # ===== 局部修改 =====
        with gr.TabItem("✏️ 局部修改"):
            gr.Markdown("""### 📖 使用流程
1. 选择项目 → 2. 加载 → 3. 选择要修改的句子 → 4. 输入新文本 → 5. **试听片段**（快速确认） → 6. **应用修改 & 重新生成全部**（100%一致）

💡 试听片段：带前后各5句上下文，使用原项目同一账号和参数，快速确认文本效果。
💡 重新生成全部：单次API调用生成整段音频，保证完美音色一致，旧版本自动备份。
""")
            with gr.Row():
                with gr.Column(scale=1):
                    edit_folder = gr.Dropdown(
                        label="📁 选择文件夹",
                        choices=get_folder_list(),
                        value="（根目录）"
                    )
                    edit_project = gr.Dropdown(label="📂 选择项目", choices=[], interactive=True)
                    with gr.Row():
                        edit_refresh_btn = gr.Button("🔄 刷新")
                        edit_load_btn = gr.Button("📂 加载", variant="primary")
                    edit_load_status = gr.Textbox(label="状态", lines=1)

                    gr.Markdown("---")
                    edit_sentence = gr.Dropdown(label="选择要修改的句子", choices=[], interactive=True)
                    edit_original = gr.Textbox(label="原文本", interactive=False, lines=3)
                    edit_new = gr.Textbox(label="新文本（留空保持原样）", lines=3, placeholder="输入修改后的内容...")

                    gr.Markdown("---")
                    preview_single_btn = gr.Button("🔊 试听片段（含上下文）", variant="primary", size="lg")
                    gr.Markdown("*使用原项目的同一账号、同一参数，带前后各5句上下文生成*")
                    preview_single_audio = gr.Audio(label="🔊 试听")
                    preview_single_download = gr.File(label="⬇️ 下载音频")
                    preview_single_status = gr.Textbox(label="", lines=1, show_label=False)

                    gr.Markdown("---")
                    apply_edit_btn = gr.Button("✅ 应用修改 & 重新生成全部", variant="stop", size="lg")
                    gr.Markdown("*修改文本后重新生成整段音频（单次API调用，100%音色一致）*")
                    apply_edit_audio = gr.Audio(label="🎵 重新生成结果")
                    apply_edit_download = gr.File(label="⬇️ 下载完整音频")
                    apply_edit_status = gr.Textbox(label="", lines=5, show_label=False)

    # ===== 事件绑定 =====

    # 风格预设切换
    STYLE_PRESETS = {
        "🎙️ 自然版（推荐）": {
            "style": """Speak naturally and at a CONSISTENT moderate pace throughout.
Maintain the SAME energy level and tone from start to finish.
Be warm, friendly and encouraging, like a real podcast conversation.
Pronounce words clearly. Do not speed up or slow down as you progress.""",
            "temp": 0.8
        },
        "📖 朗读版（更清晰）": {
            "style": """Speak clearly at a steady, moderate pace. Pronounce every word carefully.
Maintain the SAME energy level and tone from start to finish.
Be warm, friendly and natural like a podcast conversation.
Do not rush, mumble, or skip any words.""",
            "temp": 0.7
        }
    }

    def switch_preset(preset):
        p = STYLE_PRESETS.get(preset, STYLE_PRESETS["🎙️ 自然版（推荐）"])
        return p["style"], p["temp"]

    style_preset.change(
        switch_preset,
        [style_preset],
        [style_input, temp_slider]
    )

    file_input.change(load_file, [file_input], [script_input])

    # 创建文件夹
    create_folder_btn.click(
        create_folder,
        [new_folder_name],
        [folder_select, folder_status]
    ).then(
        lambda: gr.update(choices=get_folder_list()),
        [],
        [history_folder]
    ).then(
        lambda: gr.update(choices=get_folder_list()),
        [],
        [edit_folder]
    )

    # 生成音频
    gen_btn.click(
        generate_audio,
        [folder_select, project_title, script_input, style_input, v1, v2, temp_slider],
        [audio_out, status_out, folder_select, projects_html, queue_html]
    )

    # 队列管理 - 刷新
    queue_refresh_btn.click(
        lambda: task_queue.get_queue_html(),
        [],
        [queue_html]
    )

    # 队列管理 - 取消单个任务（由 HTML onclick 触发）
    def handle_cancel_task(task_id_str):
        if not task_id_str or not task_id_str.strip():
            return task_queue.get_queue_html(), ""
        try:
            task_id = int(task_id_str.strip())
            success, name, old_status = task_queue.cancel_task(task_id)
            if success:
                return task_queue.get_queue_html(), f"✅ 已取消任务 #{task_id} {name}"
            return task_queue.get_queue_html(), f"❌ 未找到任务 #{task_id}"
        except:
            return task_queue.get_queue_html(), "❌ 无效的任务ID"

    cancel_task_input.change(
        handle_cancel_task,
        [cancel_task_input],
        [queue_html, cancel_status]
    )

    # 队列管理 - 取消所有等待
    def handle_cancel_all():
        count = task_queue.cancel_all_waiting()
        return task_queue.get_queue_html(), f"✅ 已取消 {count} 个等待任务" if count > 0 else "ℹ️ 没有等待中的任务"

    cancel_all_btn.click(
        handle_cancel_all,
        [],
        [queue_html, cancel_status]
    )

    # 历史记录 - 切换文件夹
    history_folder.change(
        refresh_folder_view,
        [history_folder],
        [projects_html, history_project_select]
    )

    # 历史记录 - 刷新
    history_refresh_btn.click(
        lambda f: (refresh_folder_dropdown(f), generate_projects_html(f)),
        [history_folder],
        [history_folder, projects_html]
    ).then(
        lambda f: gr.update(choices=[f"{p['id']} | {p['title']}" for p in get_projects_in_folder(f)]),
        [history_folder],
        [history_project_select]
    )

    # 历史记录 - 删除文件夹
    delete_folder_btn.click(
        delete_folder,
        [history_folder],
        [history_folder, history_status]
    ).then(
        lambda f: generate_projects_html(f),
        [history_folder],
        [projects_html]
    )

    # 历史记录 - 加载项目（下拉框）
    load_project_btn.click(
        load_project_by_id,
        [history_project_select, history_folder],
        [history_audio, history_script, history_status]
    )

    # 历史记录 - 通过HTML点击加载
    project_id_input.change(
        load_project_by_id,
        [project_id_input, history_folder],
        [history_audio, history_script, history_status]
    )

    # 历史记录 - 删除项目
    delete_project_btn.click(
        delete_project,
        [history_project_select, history_folder],
        [projects_html, history_project_select, history_status]
    )

    # 历史记录 - 云同步
    cloud_sync_btn.click(
        hf_upload_all_local,
        [],
        [cloud_status]
    )

    # 局部修改 - 切换文件夹
    edit_folder.change(
        lambda f: gr.update(choices=get_edit_projects(f), value=None),
        [edit_folder],
        [edit_project]
    )

    # 局部修改 - 刷新
    edit_refresh_btn.click(
        lambda f: (refresh_folder_dropdown(f), gr.update(choices=get_edit_projects(f))),
        [edit_folder],
        [edit_folder, edit_project]
    )

    # 局部修改 - 加载
    edit_load_btn.click(
        load_for_edit,
        [edit_project, edit_folder],
        [edit_sentence, edit_original, edit_load_status]
    )

    # 局部修改 - 选择句子
    edit_sentence.change(
        get_sentence_text,
        [edit_project, edit_sentence, edit_folder],
        [edit_original]
    )

    # 局部修改 - 试听片段
    preview_single_btn.click(
        preview_single_sentence,
        [edit_project, edit_sentence, edit_new, edit_folder, style_input, v1, v2, temp_slider],
        [preview_single_audio, preview_single_download, preview_single_status]
    )

    # 局部修改 - 应用修改并重新生成全部
    apply_edit_btn.click(
        apply_edit_and_regenerate,
        [edit_project, edit_sentence, edit_new, edit_folder, style_input, v1, v2, temp_slider],
        [apply_edit_audio, apply_edit_download, apply_edit_status]
    )

    # 页面加载时刷新所有文件夹下拉框
    def refresh_all_folders():
        choices = get_folder_list()
        projects = generate_projects_html("（根目录）")
        return (
            gr.update(choices=choices, value="（根目录）"),
            gr.update(choices=choices, value="（根目录）"),
            gr.update(choices=choices, value="（根目录）"),
            projects
        )

    app.load(
        refresh_all_folders,
        [],
        [folder_select, history_folder, edit_folder, projects_html]
    )

if __name__ == "__main__":
    print("=" * 50)
    print("🎙️ 多人对话 TTS 工具 v12.5")
    print(f"📁 存储: {DATA_DIR}")
    print(f"🌐 Vertex AI 账号: {len(_vertex_accounts)} 个")
    for i, acct in enumerate(_vertex_accounts):
        print(f"   #{i+1} {acct['name']}")
    print(f"📋 并发策略: 同一时间只有 1 个 API 请求，多任务自动排队")
    print("=" * 50)

    # 初始化监控
    if MONITOR_ENABLED:
        init_monitor()

    app.queue(default_concurrency_limit=5)
    app.launch(server_name="0.0.0.0", server_port=7860)
