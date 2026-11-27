// Team page content. Fill in your details here; nothing else needs to change.
// - photo: put an image in frontend/public/team/ and write e.g. "/team/alex.jpg"; leave "" for the placeholder.
// - github / linkedin: full URLs; leave "" to hide the link.

export interface Person {
  name: string;
  role: string;
  photo: string;
  github: string;
  linkedin: string;
}

export const TEAM: Person[] = [
  { name: "Team member 1", role: "Role, e.g. ML and evaluation", photo: "", github: "", linkedin: "" },
  { name: "Team member 2", role: "Role, e.g. Backend API", photo: "", github: "", linkedin: "" },
  { name: "Team member 3", role: "Role, e.g. Frontend and design", photo: "", github: "", linkedin: "" },
  { name: "Team member 4", role: "Role, e.g. Data and testing", photo: "", github: "", linkedin: "" },
];

export const GUIDE: Person = {
  name: "Project guide name",
  role: "Project guide, Department name",
  photo: "",
  github: "",
  linkedin: "",
};
