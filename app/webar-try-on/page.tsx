import type { Metadata } from "next";
import WebArTryOn from "@/components/webar/WebArTryOn";

export const metadata: Metadata = {
  title: "WebAR Virtual Try-On | Curtain AI",
  description:
    "Real-time browser WebAR curtain try-on with live client-side window tracking and instant fabric recommendations.",
};

export default function WebArTryOnPage() {
  return <WebArTryOn />;
}
