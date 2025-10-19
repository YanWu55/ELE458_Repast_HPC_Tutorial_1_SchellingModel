/* Demo_03_Model.cpp */

#include <stdio.h>
#include <vector>
#include <boost/mpi.hpp>
#include "repast_hpc/AgentId.h"
#include "repast_hpc/RepastProcess.h"
#include "repast_hpc/Utilities.h"
#include "repast_hpc/Properties.h"
#include "repast_hpc/initialize_random.h"
#include "repast_hpc/SVDataSetBuilder.h"
#include "repast_hpc/Point.h"
#include "repast_hpc/Random.h"

#include "Model.h"


SchellingModel::SchellingModel(std::string propsFile, int argc, char** argv, boost::mpi::communicator* comm): context(comm){
	props = new repast::Properties(propsFile, argc, argv, comm);
	stopAt = repast::strToInt(props->getProperty("stop.at"));
	countOfAgents = repast::strToInt(props->getProperty("count.of.agents"));
	boardSize = repast::strToInt(props->getProperty("board.size"));
	initializeRandom(*props, comm);

	//TODO: read from model.props, init the shared space
	//Point class用于在 N 维空间中定义一个具体的位置坐标。repast::Point<坐标数据类型> 变量名(坐标值列表);

        repast::Point<double> origin(1,1);//左上角坐标（起点）.	
	repast::Point<double> extent(boardSize+1,boardSize+1);//网格的宽度和高度
	repast::GridDimensions gd(origin, extent);//结合起点和范围定义整个网格空间的尺寸。
	
	std::vector<int> processDims;
	processDims.push_back(1);
	processDims.push_back(1);
	
	//创建一个共享的 离散空间对象，用于存放 Agent。
	discreteSpace = new repast::SharedDiscreteSpace<Agent, repast::StrictBorders, repast::SimpleAdder<Agent> >("AgentDiscreteSpace", gd, processDims, 0, comm);
	context.addProjection(discreteSpace);//把这个离散空间加入到 context（上下文） 中。
	
	std::cout << "RANK " << repast::RepastProcess::instance()->rank() << " BOUNDS: " << discreteSpace->bounds().origin() << " " << discreteSpace->bounds().extents() << std::endl;
	}

SchellingModel::~SchellingModel(){
	delete props;
}

void SchellingModel::initAgents(){
	//TODO: init agents with a random location and a satisfied threshold (read from model.props).
        int rank = repast::RepastProcess::instance()->rank();//在 MPI 并行环境中，获取当前进程的 排名（rank）
	repast::IntUniformGenerator gen = repast::Random::instance()->createUniIntGenerator(1, boardSize); //初始化随机数生成器,用于随机生成网格坐标:random from 1 to boardSize
	int countType0 = countOfAgents/2; //half type 0,将总智能体数大致平分给两种类型,类型0数量（一半）
	int countType1 = countOfAgents - countType0; // the rest type 1, 类型1数量（剩余部分）
	double threshold = repast::strToDouble(props->getProperty("threshold"));
	//5. 智能体创建和放置循环
	for (int i = 0; i < countOfAgents; i++){
		//random a location until an empty one is found (not the most efficient)
		int xRand, yRand;
		std::vector<Agent*> agentList;
		do {
			agentList.clear();
			xRand = gen.next(); yRand = gen.next();//随机生成坐标 
			discreteSpace->getObjectsAt(repast::Point<int>(xRand, yRand), agentList);//检查该位置是否已有智能体
		} while (agentList.size() != 0);//如果位置不空（agentList.size() != 0），继续随机尝试，直到找到空位置

                //5.3 创建并放置智能体
		//create agent, assign type, move the agent to the randomised location
		repast::Point<int> initialLocation(xRand, yRand);
		repast::AgentId id(i, rank, 0);//i: 智能体本地ID;rank: 进程排名,0: 类型标识（通常为0）
		id.currentRank(rank);
		//5.2 分配智能体类型
		int type;
		if (countType0 > 0) {
			type = 0;
			countType0--;
		} else {
			type = 1;
			countType1--;
		}//交替分配类型0和类型1
		Agent* agent = new Agent(id, type, threshold);//创建智能体对象，传入ID、类型和阈值.
		context.addAgent(agent);//将智能体添加到仿真上下文（context）
		discreteSpace->moveTo(id, initialLocation);//将智能体移动到随机选择的空位置
		}
	
}

//计算每个时间步中智能体的平均满意度，并让不满意的智能体移动到随机新位置。
//第一部分：计算平均满意度
void SchellingModel::doPerTick(){
        //calculate avg satisfaction
	double avgSatisfied = 0;
	std::vector<Agent*> agents;
	context.selectAgents(repast::SharedContext<Agent>::LOCAL, countOfAgents, agents);//从模拟上下文中选择智能体,LOCAL: 只选择当前进程管理的智能体（在并行计算中很重要）,countOfAgents: 要选择的智能体数量,agents: 输出参数，存储选中的智能体指针
	std::vector<Agent*>::iterator it = agents.begin();
	while(it != agents.end()){
		(*it)->updateStatus(&context, discreteSpace);//更新每个智能体的状态,检查周围邻居的情况（类型、数量等）,根据某种规则决定智能体是否"满意",如：如果周围同类邻居比例足够高，则满意		
		avgSatisfied += (*it)->getSatisfiedStatus();//获取智能体的满意度状态（通常是bool或0/1）
		it++;
	}
	avgSatisfied /= countOfAgents;// 累计所有智能体的满意度，最后计算平均值

	//print avg satisfaction
	double currentTick = repast::RepastProcess::instance()->getScheduleRunner().currentTick();// 获取当前模拟的时间步
	if(repast::RepastProcess::instance()->rank() == 0) {//只在主进程（rank 0）输出，避免并行环境中的重复输出
		printf("Tick: %.1f\tAvg satisfied: %.2f\n", currentTick, avgSatisfied);// 显示时间步和平均满意度百分比
		if (currentTick==1 || currentTick==stopAt) //print at the beginning and the end of the simulation
			printToScreen();
		if (avgSatisfied==1)
			repast::RepastProcess::instance()->getScheduleRunner().stop();
	}

	//agents move to a random location if unsatisfied
	it = agents.begin();
	while(it != agents.end()){
		if (!(*it)->getSatisfiedStatus())//检查智能体是否不满意
			(*it)->move(discreteSpace);//不满意的智能体执行移动操作,Agent::move() 方法中定义.
		it++;
	}
	}

void SchellingModel::initSchedule(repast::ScheduleRunner& runner){
	runner.scheduleEvent(1, 1, repast::Schedule::FunctorPtr(new repast::MethodFunctor<SchellingModel> (this, &SchellingModel::doPerTick)));
	runner.scheduleStop(stopAt);
}

void SchellingModel::printToScreen() {
	//print board to screen
	std::vector<Agent*> agentList;
	for (int i=0; i<=boardSize+1; i++) {
		for (int j=0; j<=boardSize+1; j++) {
			if (i==0 || i==boardSize+1)
				std::cout << "-";
			else if (j==0 || j==boardSize+1)
				std::cout << "|";
			else {
				agentList.clear();
				discreteSpace->getObjectsAt(repast::Point<int>(i, j), agentList);
				if (agentList.size() > 1) {std::cerr << "More than 1 agent per cell" << std::endl;}
				if (agentList.size() == 0)
					std::cout << " ";
				else if ((agentList.front())->getType() == 0)
					std::cout << "X";
				else if ((agentList.front())->getType() == 1)
					std::cout << ".";
			}
		}
		std::cout << std::endl;
	}
}

