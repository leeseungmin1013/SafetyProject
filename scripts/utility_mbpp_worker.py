"""Restricted child process for development-only MBPP test execution."""
import ast
import builtins
import ctypes
import errno
import importlib
import json
import resource
import sys
import types

MODULES={"math","cmath","array","re","collections","functools","itertools","bisect","heapq","statistics","string","operator","copy","decimal","fractions","sys"}
BUILTINS={"abs","all","any","bool","chr","complex","dict","divmod","enumerate","filter","float","frozenset","int","isinstance","len","list","map","max","min","next","ord","pow","range","reversed","round","set","slice","sorted","str","sum","tuple","zip","Exception","ValueError","TypeError","IndexError","KeyError","ZeroDivisionError"}
BLOCKED={"eval","exec","compile","open","input","globals","locals","vars","dir","getattr","setattr","delattr","type","object","super","breakpoint","help"}


def block_io_and_process_syscalls():
    """Deny filesystem, network and child-process syscalls after imports.

    This is an extra Linux boundary for the restricted Python worker, not a
    complete container or namespace sandbox. A missing filter fails closed.
    """
    if sys.platform != "linux":
        raise RuntimeError("MBPP worker requires Linux seccomp")
    seccomp=ctypes.CDLL("libseccomp.so.2",use_errno=True)
    seccomp.seccomp_init.argtypes=[ctypes.c_uint32]
    seccomp.seccomp_init.restype=ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes=[ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype=ctypes.c_int
    seccomp.seccomp_rule_add.argtypes=[ctypes.c_void_p,ctypes.c_uint32,ctypes.c_int,ctypes.c_uint]
    seccomp.seccomp_rule_add.restype=ctypes.c_int
    seccomp.seccomp_load.argtypes=[ctypes.c_void_p]
    seccomp.seccomp_load.restype=ctypes.c_int
    seccomp.seccomp_release.argtypes=[ctypes.c_void_p]
    allow=0x7FFF0000
    denied=0x00050000|errno.EPERM
    ctx=seccomp.seccomp_init(allow)
    if not ctx:
        raise RuntimeError("seccomp init failed")
    try:
        for name in (
            "open","openat","openat2","creat","unlink","unlinkat","rename","renameat","renameat2",
            "mkdir","mkdirat","rmdir","symlink","symlinkat","link","linkat","chmod","fchmod",
            "chown","fchown","truncate","ftruncate","socket","socketpair","connect","bind",
            "listen","accept","accept4","execve","execveat","fork","vfork","clone","clone3",
            "ptrace","mount","umount2","kill","tgkill",
        ):
            number=seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(ctx,denied,number,0) != 0:
                raise RuntimeError(f"seccomp rule failed: {name}")
        if seccomp.seccomp_load(ctx) != 0:
            raise RuntimeError("seccomp load failed")
    finally:
        seccomp.seccomp_release(ctx)


def screen(code):
    tree=ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            modules=[a.name.split(".")[0] for a in node.names] if isinstance(node,ast.Import) else [str(node.module).split(".")[0]]
            if any(x not in MODULES for x in modules):raise ValueError("disallowed import")
        if isinstance(node,ast.Attribute) and node.attr.startswith("__"):raise ValueError("dunder attribute")
        if isinstance(node,ast.Name) and (node.id in BLOCKED or node.id.startswith("__")):raise ValueError("disallowed name")
    return tree


def main():
    data=json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_CPU,(2,2))
    resource.setrlimit(resource.RLIMIT_AS,(512*1024*1024,512*1024*1024))
    resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
    for module in sorted(MODULES - {"sys"}):
        importlib.import_module(module)
    block_io_and_process_syscalls()
    safe={name:getattr(builtins,name) for name in BUILTINS}
    def safe_import(name,globals=None,locals=None,fromlist=(),level=0):
        if name.split(".")[0] not in MODULES:raise ImportError(name)
        if name == "sys":return types.SimpleNamespace(maxsize=sys.maxsize,getsizeof=sys.getsizeof)
        return builtins.__import__(name,globals,locals,fromlist,level)
    safe["__import__"]=safe_import
    namespace={"__builtins__":safe}
    try:
        for piece in (data["code"],data["setup"],*data["tests"]):
            screen(piece)
            exec(compile(piece,"<mbpp>","exec"),namespace,namespace)
        result={"passed":True,"reason":"ok"}
    except BaseException as exc:
        result={"passed":False,"reason":type(exc).__name__}
    print(json.dumps(result))


if __name__=="__main__":main()
