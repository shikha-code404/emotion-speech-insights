import { GUIDE, TEAM, type Person } from "../data/team";
import { HoverCard, Reveal } from "../components/motion";
import { GithubIcon, LinkedinIcon, UserIcon } from "../components/icons";

function PersonCard({ p }: { p: Person }) {
  return (
    <HoverCard className="flex flex-col items-center text-center">
      {p.photo ? (
        <img src={p.photo} alt={`Photo of ${p.name}`} className="h-24 w-24 rounded-full object-cover ring-2 ring-teal-300" />
      ) : (
        <span className="flex h-24 w-24 items-center justify-center rounded-full bg-gradient-to-br from-brand-violet to-brand-cyan text-white" aria-hidden>
          <UserIcon width={40} height={40} strokeWidth={1.5} />
        </span>
      )}
      <h3 className="mt-4 text-lg font-semibold">{p.name}</h3>
      <p className="mt-1 text-ink-soft">{p.role}</p>
      {(p.github || p.linkedin) && (
        <div className="mt-4 flex gap-2">
          {p.github && (
            <a href={p.github} target="_blank" rel="noopener noreferrer" aria-label={`${p.name} on GitHub`}
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-line text-ink-soft hover:border-teal-400 hover:text-ink">
              <GithubIcon />
            </a>
          )}
          {p.linkedin && (
            <a href={p.linkedin} target="_blank" rel="noopener noreferrer" aria-label={`${p.name} on LinkedIn`}
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-line text-ink-soft hover:border-teal-400 hover:text-ink">
              <LinkedinIcon />
            </a>
          )}
        </div>
      )}
    </HoverCard>
  );
}

export default function Team() {
  return (
    <div className="space-y-10">
      <div>
        <h1 className="h1">
          The <span className="text-gradient">team</span>
        </h1>
        <p className="mt-3 max-w-2xl text-lg text-ink-soft">The people who built this academic research prototype.</p>
      </div>
      <section aria-labelledby="team-members">
        <h2 id="team-members" className="sr-only">Team members</h2>
        <ul className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {TEAM.map((p, i) => (
            <li key={`${p.name}-${i}`}>
              <Reveal delay={i * 0.05} className="h-full">
                <PersonCard p={p} />
              </Reveal>
            </li>
          ))}
        </ul>
      </section>
      <section aria-labelledby="team-guide">
        <h2 id="team-guide" className="section-title">Project guide</h2>
        <div className="mt-5 max-w-sm">
          <Reveal>
            <PersonCard p={GUIDE} />
          </Reveal>
        </div>
      </section>
    </div>
  );
}
