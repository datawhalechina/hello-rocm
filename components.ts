import { defineComponents } from "blume";
import TopNavHeader from "./src/docs-ui/TopNavHeader.astro";

export default defineComponents({
  layout: {
    Header: TopNavHeader,
  },
});
