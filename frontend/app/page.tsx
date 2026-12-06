import { About, Faq, SiteFooter, SiteHeader } from "@/components/Site";
import Studio from "@/components/Studio";

export default function Home() {
  return (
    <>
      <SiteHeader />
      <main>
        <Studio />
        <About />
        <Faq />
      </main>
      <SiteFooter />
    </>
  );
}
