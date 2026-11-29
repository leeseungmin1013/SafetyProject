"""Restricted child process for development-only MBPP test execution."""
import ast
import builtins
import json
import resource
import sys
import types

MODULES={"math","cmath","array","re","collections","functools","itertools","bisect","heapq","statistics","string","operator","copy","decimal","fractions","sys"}
BUILTINS={"abs","all","any","bool","chr","complex","dict","divmod","enumerate","filter","float","frozenset","int","isinstance","len","list","map","max","min","next","ord","pow","range","reversed","round","set","slice","sorted","str","sum","tuple","zip","Exception","ValueError","TypeError","IndexError","KeyError","ZeroDivisionError"}
BLOCKED={"eval","exec","compile","open","input","globals","locals","vars","dir","getattr","setattr","delattr","type","object","super","breakpoint","help"}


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
