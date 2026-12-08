import { memo } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import remarkMath from "remark-math";
import remarkGfm from "remark-gfm";
import rehypeKatex from "rehype-katex";
import { Prism as SyntaxHighlighter } from "react-syntax-highlighter";
import { vscDarkPlus, vs } from "react-syntax-highlighter/dist/esm/styles/prism";
import "katex/dist/katex.min.css";

// Built once per theme. A fresh `components` object on every render gives react-markdown a new component
// type for each code block, so it unmounts and remounts every highlighted block: that is the flicker.
const makeComponents = (dark: boolean): Components => ({
  code({ className, children, ...rest }) {
    const m = /language-(\w+)/.exec(className || "");
    const s = String(children).replace(/\n$/, "");
    if (m || s.includes("\n"))
      return (
        <SyntaxHighlighter language={m?.[1] ?? "text"} style={dark ? vscDarkPlus : vs} PreTag="div"
          customStyle={{ margin: 0, background: "transparent", fontSize: 12.5 }}>{s}</SyntaxHighlighter>
      );
    return <code className="inline" {...rest}>{children}</code>;
  },
  pre: ({ children }) => <pre className="codeblock">{children}</pre>,
});
const COMPONENTS = { dark: makeComponents(true), light: makeComponents(false) };
const REMARK = [remarkGfm, remarkMath];
const REHYPE = [rehypeKatex];

// memo: typing in the editor re-renders ProblemView; the markdown only re-renders when its text or theme changes.
export default memo(function Markdown({ text, dark }: { text: string; dark: boolean }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={REMARK} rehypePlugins={REHYPE} components={COMPONENTS[dark ? "dark" : "light"]}>
        {text}
      </ReactMarkdown>
    </div>
  );
});
